# hg_gin.py
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import global_add_pool, global_mean_pool

# -----------------------------
# Optional fast kNN (torch-cluster)
# We still enforce cosine kNN by L2-normalizing first:
# Euclidean distance on normalized vectors is monotonic with cosine similarity.
# -----------------------------
_HAS_TORCH_CLUSTER = False
_knn_graph_fast = None
try:
    from torch_cluster import knn_graph as _knn_graph_fast  # type: ignore

    _HAS_TORCH_CLUSTER = True
except Exception:
    _HAS_TORCH_CLUSTER = False
    _knn_graph_fast = None


def _empty_edge_index(device: torch.device) -> torch.Tensor:
    return torch.empty((2, 0), dtype=torch.long, device=device)


@torch.no_grad()
def knn_graph_cosine_fallback(
    x: torch.Tensor,
    batch: Optional[torch.Tensor],
    k: int,
    loop: bool = False,
) -> torch.Tensor:
    """
    纯 PyTorch 的 cosine-kNN 构造（按图分组，O(n^2)）。
    返回 edge_index: [2, E]，方向为 neighbor -> center（source -> target）。
    论文式(4)(5)：用余弦相似度选 top-k。
    """
    device = x.device
    n = int(x.size(0))
    if batch is None:
        batch = torch.zeros(n, dtype=torch.long, device=device)

    if n == 0 or k <= 0:
        return _empty_edge_index(device)

    edge_src = []
    edge_dst = []

    # L2 normalize so dot product = cosine similarity
    x = F.normalize(x.to(torch.float), p=2, dim=-1)

    for g in batch.unique(sorted=True):
        idx = (batch == g).nonzero(as_tuple=False).view(-1)
        ng = int(idx.numel())
        if ng <= 1:
            continue

        k_eff = min(k, ng - 1) if not loop else min(k, ng)
        if k_eff <= 0:
            continue

        xg = x.index_select(0, idx)  # [ng, F]
        sim = xg @ xg.t()            # [ng, ng] cosine similarity in [-1, 1]

        if not loop:
            sim.fill_diagonal_(-float("inf"))

        # For each center i, pick top-k most similar neighbors j
        nn_idx = sim.topk(k_eff, dim=-1, largest=True).indices  # [ng, k_eff]

        dst = idx.repeat_interleave(k_eff)            # center i
        src = idx[nn_idx.reshape(-1)]                 # neighbor j
        edge_src.append(src)
        edge_dst.append(dst)

    if not edge_src:
        return _empty_edge_index(device)

    return torch.stack([torch.cat(edge_src), torch.cat(edge_dst)], dim=0)


@torch.no_grad()
def knn_graph_cosine(
    x: torch.Tensor,
    batch: Optional[torch.Tensor],
    k: int,
    loop: bool = False,
) -> torch.Tensor:
    """
    cosine-kNN 构造：
    - 若 torch-cluster 可用：先 L2 normalize，再用欧氏 knn_graph（与 cosine 排序等价）
    - 否则：fallback O(n^2)
    """
    device = x.device
    if k <= 0 or x.numel() == 0:
        return _empty_edge_index(device)

    if batch is None:
        batch = torch.zeros(int(x.size(0)), dtype=torch.long, device=device)

    x_norm = F.normalize(x.to(torch.float), p=2, dim=-1)

    if _HAS_TORCH_CLUSTER:
        # torch-cluster knn_graph uses Euclidean; on normalized vectors => cosine ranking equivalent
        return _knn_graph_fast(x_norm, k, batch=batch, loop=loop)  # type: ignore[arg-type]

    return knn_graph_cosine_fallback(x_norm, batch=batch, k=k, loop=loop)


def _segment_softmax(
    scores: torch.Tensor,  # [E, H]
    index: torch.Tensor,   # [E] target node id
    num_nodes: int,
) -> torch.Tensor:
    """
    对每个 target 节点分组、对每个 head 独立做 softmax。
    尽量使用 PyTorch 原生 scatter_reduce_ / scatter_add_；否则退化为循环（TU 小图可接受）。
    """
    device = scores.device
    E, H = int(scores.size(0)), int(scores.size(1))
    if E == 0:
        return scores

    # Prefer PyTorch scatter_reduce_ if available
    tmp = torch.zeros(1, device=device)
    if hasattr(tmp, "scatter_reduce_"):
        idx2 = index.view(-1, 1).expand(-1, H)  # [E, H]

        max_per = torch.full((num_nodes, H), -float("inf"), device=device, dtype=scores.dtype)
        max_per.scatter_reduce_(0, idx2, scores, reduce="amax", include_self=True)

        exp = torch.exp(scores - max_per.index_select(0, index))
        sum_per = torch.zeros((num_nodes, H), device=device, dtype=scores.dtype)
        sum_per.scatter_add_(0, idx2, exp)

        denom = sum_per.index_select(0, index).clamp_min(1e-16)
        return exp / denom

    # Fallback: loop over nodes (slow but safe)
    out = torch.empty_like(scores)
    for i in range(num_nodes):
        mask = (index == i)
        if mask.any():
            out[mask] = torch.softmax(scores[mask], dim=0)
    return out


class MultiHeadNeighborAttention(nn.Module):
    """
    多头邻域注意力聚合，贴近论文式(7)(8)(9)的 GAT 风格实现：
      e_{i,j} = LeakyReLU( a^T [W h_i || W h_j] )
      α_{i,j} = softmax_j(e_{i,j})
      h_i = Σ_j α_{i,j} (W h_j)

    - edge_index: [2, E] (source -> target)
    - 输出维度为 hidden_dim（head concat）
    """

    def __init__(self, hidden_dim: int, heads: int, attn_dropout: float, negative_slope: float = 0.2):
        super().__init__()
        if hidden_dim % heads != 0:
            raise ValueError(f"hidden_dim={hidden_dim} must be divisible by heads={heads}")
        self.hidden_dim = int(hidden_dim)
        self.heads = int(heads)
        self.head_dim = self.hidden_dim // self.heads

        self.W = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.a = nn.Parameter(torch.empty(self.heads, 2 * self.head_dim))
        nn.init.xavier_uniform_(self.a)

        self.attn_dropout = float(attn_dropout)
        self.negative_slope = float(negative_slope)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        device = x.device
        N = int(x.size(0))
        if edge_index.numel() == 0 or N == 0:
            return torch.zeros((N, self.hidden_dim), device=device, dtype=x.dtype)

        src, dst = edge_index[0], edge_index[1]  # source -> target
        E = int(src.numel())

        xw = self.W(x)  # [N, hidden_dim]
        xw = xw.view(N, self.heads, self.head_dim)  # [N, H, D]

        x_i = xw.index_select(0, dst)  # [E, H, D]
        x_j = xw.index_select(0, src)  # [E, H, D]

        cat = torch.cat([x_i, x_j], dim=-1)  # [E, H, 2D]
        # (cat * a).sum(-1) => [E, H]
        e = (cat * self.a.unsqueeze(0)).sum(dim=-1)
        e = F.leaky_relu(e, negative_slope=self.negative_slope)

        alpha = _segment_softmax(e, dst, num_nodes=N)  # [E, H]
        alpha = F.dropout(alpha, p=self.attn_dropout, training=self.training)

        msg = alpha.unsqueeze(-1) * x_j  # [E, H, D]

        out = torch.zeros((N, self.heads, self.head_dim), device=device, dtype=msg.dtype)
        out.index_add_(0, dst, msg)  # sum aggregation
        out = out.reshape(N, self.hidden_dim)
        return out


def _make_mlp(dim: int, mlp_ratio: float, dropout: float) -> nn.Sequential:
    inner = max(1, int(dim * mlp_ratio))
    return nn.Sequential(
        nn.Linear(dim, inner),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(inner, dim),
    )


class HGGINLayer(nn.Module):
    """
    对齐论文的单层（第 l 层）更新逻辑：
      1) 原始邻域内注意力聚合 -> h_i^{original}   (式7-9)
      2) kNN 隐式邻域内注意力聚合 -> h_i^{kNN}    (式7-9)
      3) 第二层注意力：计算 β_i 融合两路邻域信息 (式10)
      4) GIN-style 更新：MLP( (1+ε)h_i + β*h_original + (1-β)*h_kNN ) (式11)
    """

    def __init__(
        self,
        hidden_dim: int,
        heads: int,
        dropout: float,
        attn_dropout: float,
        mlp_ratio: float,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)

        # First-layer attention: local (original edges) and global (kNN edges) separately
        self.local_attn = MultiHeadNeighborAttention(hidden_dim, heads=heads, attn_dropout=attn_dropout)
        self.knn_attn = MultiHeadNeighborAttention(hidden_dim, heads=heads, attn_dropout=attn_dropout)

        # Second-layer attention (neighborhood-type attention): β_i (式10)
        self.Wo = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.Wk = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.q = nn.Parameter(torch.empty(hidden_dim))
        nn.init.normal_(self.q, mean=0.0, std=0.02)

        # GIN ε (learnable)
        self.eps = nn.Parameter(torch.zeros(1))

        # MLP(l) in Eq.(11)
        self.mlp = _make_mlp(hidden_dim, mlp_ratio=mlp_ratio, dropout=dropout)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        knn_edge_index: torch.Tensor,
    ) -> torch.Tensor:
        device = h.device

        # 1) Local attention aggregation on original neighborhood
        h_original = self.local_attn(h, edge_index)
        h_original = F.elu(h_original)

        # 2) Global attention aggregation on kNN neighborhood
        if knn_edge_index.numel() == 0:
            h_knn = torch.zeros_like(h_original, device=device)
        else:
            h_knn = self.knn_attn(h, knn_edge_index)
            h_knn = F.elu(h_knn)

        # 3) Second-layer attention β_i (Eq.10)
        so = (F.relu(self.Wo(h_original)) * self.q).sum(dim=-1, keepdim=True)  # [N,1]
        sk = (F.relu(self.Wk(h_knn)) * self.q).sum(dim=-1, keepdim=True)       # [N,1]
        beta = torch.softmax(torch.cat([so, sk], dim=1), dim=1)[:, 0:1]        # [N,1]

        # 4) GIN-like update with ε and MLP (Eq.11)
        fused = beta * h_original + (1.0 - beta) * h_knn
        z = (1.0 + self.eps) * h + fused
        out = self.mlp(z)
        out = F.dropout(out, p=self.dropout, training=self.training)
        return out


class HGGinNet(nn.Module):
    """
    对齐论文 HG-GIN 的整体前向：
      - 输入 embedding
      - L 层 HGGINLayer（每层可动态重算 kNN）
      - READOUT + CONCAT over l=0..L (Eq.12)
      - MLP classifier
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_classes: int,
        num_layers: int = 4,
        heads: int = 4,
        k: int = 2,
        dropout: float = 0.5,
        attn_dropout: float = 0.1,
        mlp_ratio: float = 2.0,
        readout: str = "sum",   # sum/mean
        jk: str = "concat",     # concat/last  (这里表示是否 CONCAT 各层 READOUT)
        knn_dynamic: bool = True,
    ):
        super().__init__()
        self.k = int(k)
        self.knn_dynamic = bool(knn_dynamic)
        self.readout = str(readout)
        self.jk = str(jk)
        self.dropout = float(dropout)
        self.num_layers = int(num_layers)

        self.node_encoder = nn.Linear(int(in_dim), int(hidden_dim))

        self.layers = nn.ModuleList(
            [
                HGGINLayer(
                    hidden_dim=hidden_dim,
                    heads=heads,
                    dropout=dropout,
                    attn_dropout=attn_dropout,
                    mlp_ratio=mlp_ratio,
                )
                for _ in range(num_layers)
            ]
        )

        # Eq.(12): concat READOUT from l=0..L => (num_layers + 1) * hidden_dim
        out_dim = hidden_dim * (num_layers + 1) if self.jk == "concat" else hidden_dim

        self.classifier = nn.Sequential(
            nn.Linear(out_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def _pool(self, h: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        if self.readout == "mean":
            return global_mean_pool(h, batch)
        return global_add_pool(h, batch)

    def forward(self, data) -> torch.Tensor:
        x = data.x
        edge_index = data.edge_index
        batch = getattr(data, "batch", None)

        if batch is None:
            batch = x.new_zeros(x.size(0), dtype=torch.long)

        # l = 0 initial embedding H^(0)
        h = self.node_encoder(x.to(torch.float))
        h = F.dropout(h, p=self.dropout, training=self.training)

        readouts = [self._pool(h, batch)]  # READOUT(H^(0))

        # static kNN if needed
        knn_edge_static = None
        if (not self.knn_dynamic) and self.k > 0:
            knn_edge_static = knn_graph_cosine(h, batch=batch, k=self.k, loop=False)

        for layer in self.layers:
            if self.k <= 0:
                knn_edge = _empty_edge_index(h.device)
            else:
                if self.knn_dynamic:
                    knn_edge = knn_graph_cosine(h, batch=batch, k=self.k, loop=False)
                else:
                    knn_edge = knn_edge_static if knn_edge_static is not None else _empty_edge_index(h.device)

            h = layer(h, edge_index=edge_index, knn_edge_index=knn_edge)
            readouts.append(self._pool(h, batch))  # READOUT(H^(l))

        if self.jk == "concat":
            g = torch.cat(readouts, dim=-1)  # CONCAT over l=0..L (Eq.12)
        else:
            g = readouts[-1]

        logits = self.classifier(g)
        return logits