# baselines/hypergcn.py
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_add_pool, global_mean_pool
from torch_geometric.utils import to_undirected
from torch_scatter import scatter_add, scatter_max, scatter_min


class HyperGCNNet(nn.Module):
    """
    HyperGCN (NeurIPS 2019) 图分类 baseline（适配本仓库 gcn.py/gat.py 风格）：

    - 先把输入图转成“超图”：
        * 若 data.hyperedge_index 存在：直接用它（[2, E_inc]，行=[node_id, hyperedge_id]）
        * 否则若 data.inc_ego_index 存在：直接用它（同格式）
        * 否则：从 data.edge_index 构造 ego 超边 e_i = {i} ∪ N(i)
    - 对每条超边 e，选取“最大差异”对 (i_e, j_e)，并做超边的线性近似：
        * mode="pair":      1-HyperGCN（每条超边只加 1 条边 i_e--j_e）
        * mode="mediators": HyperGCN（带 mediator，2|e|-3 条边；权重均分，和为 1）
    - 在近似后的加权图上跑 GCNConv（PyG 自动做 D^{-1/2} A D^{-1/2} 归一化）
    - READOUT(sum/mean) + JK(concat/last) + MLP 分类头
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_classes: int,
        num_layers: int = 4,
        dropout: float = 0.5,
        readout: str = "sum",  # sum/mean
        jk: str = "concat",  # concat/last
        mode: str = "mediators",  # mediators|pair
        tie_break_noise: float = 0.0,  # 训练时给选 pair 的特征加极小噪声用于打破 tie（可设 0）
        coalesce_undirected: bool = True,  # to_undirected 时合并重复边（权重相加）
    ):
        super().__init__()
        if readout not in ("sum", "mean"):
            raise ValueError(f"[HyperGCN] readout must be 'sum' or 'mean', got {readout}")
        if jk not in ("concat", "last"):
            raise ValueError(f"[HyperGCN] jk must be 'concat' or 'last', got {jk}")
        if mode not in ("mediators", "pair"):
            raise ValueError(f"[HyperGCN] mode must be 'mediators' or 'pair', got {mode}")

        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.readout = str(readout)
        self.jk = str(jk)
        self.mode = str(mode)
        self.tie_break_noise = float(tie_break_noise)
        self.coalesce_undirected = bool(coalesce_undirected)

        self.node_encoder = nn.Linear(int(in_dim), self.hidden_dim)

        self.convs = nn.ModuleList(
            [
                GCNConv(
                    in_channels=self.hidden_dim,
                    out_channels=self.hidden_dim,
                    improved=False,
                    cached=False,
                    add_self_loops=True,
                    normalize=True,
                    bias=True,
                )
                for _ in range(self.num_layers)
            ]
        )

        out_dim = self.hidden_dim * (self.num_layers + 1) if self.jk == "concat" else self.hidden_dim
        self.classifier = nn.Sequential(
            nn.Linear(out_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, int(num_classes)),
        )

    def _pool(self, h: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        if self.readout == "mean":
            return global_mean_pool(h, batch)
        return global_add_pool(h, batch)

    @staticmethod
    def _build_ego_incidence(edge_index: torch.Tensor, num_nodes: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        ego 超边：每个节点 i 对应超边 e_i = {i} ∪ N(i)
        incidence: (src=node, dst=hyperedge_id)，且这里 hyperedge_id 与 node_id 对齐（dst==anchor node id）
        """
        edge_index = to_undirected(edge_index, num_nodes=int(num_nodes))
        src = edge_index[1].contiguous()
        dst = edge_index[0].contiguous()
        self_idx = torch.arange(int(num_nodes), device=edge_index.device)
        src = torch.cat([src, self_idx], dim=0)
        dst = torch.cat([dst, self_idx], dim=0)
        return src.long(), dst.long()

    def _get_incidence(self, data, num_nodes: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        返回 (inc_src, inc_dst, M=num_hyperedges)
        期望的 incidence 格式与 PyG HypergraphConv 兼容：hyperedge_index [2, E_inc]。
        """
        for key in ("hyperedge_index", "inc_ego_index"):
            idx = getattr(data, key, None)
            if isinstance(idx, torch.Tensor) and idx.dim() == 2 and idx.size(0) == 2:
                inc_src = idx[0].long()
                inc_dst = idx[1].long()
                M = int(inc_dst.max().item()) + 1 if inc_dst.numel() > 0 else 0
                return inc_src, inc_dst, M

        inc_src, inc_dst = self._build_ego_incidence(data.edge_index, num_nodes=num_nodes)
        return inc_src, inc_dst, int(num_nodes)

    def _to_undirected_weighted(
        self,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        num_nodes: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if edge_index.numel() == 0:
            return edge_index, edge_weight

        if not self.coalesce_undirected:
            rev = edge_index.flip(0)
            ei = torch.cat([edge_index, rev], dim=1)
            ew = torch.cat([edge_weight, edge_weight], dim=0)
            return ei, ew

        # 兼容不同 PyG 版本：reduce 参数可能不存在
        try:
            ei, ew = to_undirected(edge_index, edge_weight, num_nodes=int(num_nodes), reduce="add")
        except TypeError:
            ei, ew = to_undirected(edge_index, edge_weight, num_nodes=int(num_nodes))
        return ei, ew

    def _hypergcn_graph_from_incidence(
        self,
        h_sel: torch.Tensor,  # [N,d]（通常是 detach 后的）
        inc_src: torch.Tensor,  # [E_inc]
        inc_dst: torch.Tensor,  # [E_inc]
        num_nodes: int,
        num_hyperedges: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        根据 HyperGCN 的 pair/mediators expansion，从 incidence 构造加权图 (edge_index, edge_weight)。

        这里用一个高效近似来找 (i_e, j_e)：
          - 对每条超边 e，先在每个特征维度上做 max/min；
          - 选取 (max-min) 最大的那个维度；
          - 该维度的 argmax 与 argmin 对应节点作为 (i_e, j_e)。
        """
        device = h_sel.device
        N = int(num_nodes)
        M = int(num_hyperedges)

        if N <= 0 or M <= 0 or inc_src.numel() == 0:
            return (
                torch.empty((2, 0), dtype=torch.long, device=device),
                torch.empty((0,), dtype=torch.float, device=device),
            )

        x = h_sel[inc_src]  # [E_inc,d]
        if self.training and self.tie_break_noise > 0:
            x = x + self.tie_break_noise * torch.randn_like(x)

        sizes = scatter_add(torch.ones((inc_dst.size(0),), device=device), inc_dst, dim=0, dim_size=M).to(torch.long)

        max_val, argmax = scatter_max(x, inc_dst, dim=0, dim_size=M)  # [M,d], [M,d]
        min_val, argmin = scatter_min(x, inc_dst, dim=0, dim_size=M)  # [M,d], [M,d]

        delta = max_val - min_val  # [M,d]
        dim_idx = delta.argmax(dim=-1)  # [M]

        rows = torch.arange(M, device=device)
        pos_max = argmax[rows, dim_idx].clamp(min=0)  # indices into inc_src
        pos_min = argmin[rows, dim_idx].clamp(min=0)

        i = inc_src[pos_max]  # [M]
        j = inc_src[pos_min]  # [M]

        mask_pair = sizes >= 2
        u0 = i[mask_pair]
        v0 = j[mask_pair]

        if u0.numel() == 0:
            return (
                torch.empty((2, 0), dtype=torch.long, device=device),
                torch.empty((0,), dtype=torch.float, device=device),
            )

        if self.mode == "pair":
            w0 = torch.ones((u0.size(0),), dtype=torch.float, device=device)
            edge_index = torch.stack([u0, v0], dim=0)
            edge_weight = w0
            edge_index, edge_weight = self._to_undirected_weighted(edge_index, edge_weight, num_nodes=N)
            return edge_index, edge_weight

        # mediators: 每条超边 e 的 2|e|-3 条边均分权重（和为 1）
        denom = (2 * sizes - 3).clamp(min=1).to(torch.float)  # [M]
        w_e = torch.ones((M,), dtype=torch.float, device=device)  # 默认超边权重=1

        w0 = (w_e / denom)[mask_pair]

        size_inc = sizes[inc_dst]
        i_inc = i[inc_dst]
        j_inc = j[inc_dst]
        mask_m = (size_inc >= 3) & (inc_src != i_inc) & (inc_src != j_inc)

        if bool(mask_m.any().item()):
            dst_m = inc_dst[mask_m]
            wm = (w_e[dst_m] / denom[dst_m])  # [Em]

            um = torch.cat([i_inc[mask_m], j_inc[mask_m]], dim=0)
            vm = torch.cat([inc_src[mask_m], inc_src[mask_m]], dim=0)
            wm2 = torch.cat([wm, wm], dim=0)

            u = torch.cat([u0, um], dim=0)
            v = torch.cat([v0, vm], dim=0)
            w = torch.cat([w0, wm2], dim=0)
        else:
            u, v, w = u0, v0, w0

        edge_index = torch.stack([u, v], dim=0).long()
        edge_weight = w.float()
        edge_index, edge_weight = self._to_undirected_weighted(edge_index, edge_weight, num_nodes=N)
        return edge_index, edge_weight

    def forward(self, data) -> torch.Tensor:
        x = data.x
        if x is None:
            raise ValueError("[HyperGCN] data.x is None.")

        batch = getattr(data, "batch", None)
        if batch is None:
            batch = x.new_zeros(x.size(0), dtype=torch.long)

        N = int(x.size(0))

        h = self.node_encoder(x.to(torch.float))
        h = F.dropout(h, p=self.dropout, training=self.training)

        readouts = [self._pool(h, batch)]  # l=0

        # incidence（超边集合）在一次 forward 内固定；但每层根据当前 h 重建近似图
        inc_src, inc_dst, M = self._get_incidence(data, num_nodes=N)

        for conv in self.convs:
            with torch.no_grad():
                edge_index, edge_weight = self._hypergcn_graph_from_incidence(
                    h_sel=h.detach(),
                    inc_src=inc_src,
                    inc_dst=inc_dst,
                    num_nodes=N,
                    num_hyperedges=M,
                )

            h = conv(h, edge_index, edge_weight=edge_weight)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            readouts.append(self._pool(h, batch))

        if self.jk == "concat":
            g = torch.cat(readouts, dim=-1)
        else:
            g = readouts[-1]

        return self.classifier(g)