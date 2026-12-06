# baselines/heal.py
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv


def _mlp(dim: int) -> nn.Sequential:
    # GIN 的 MLP：hidden -> hidden
    return nn.Sequential(
        nn.Linear(dim, dim),
        nn.ReLU(),
        nn.Linear(dim, dim),
    )


class GINNodeEncoder(nn.Module):
    r"""
    论文中的 GNN-based encoder（实现用 GIN）：
      输入 x, edge_index -> 输出节点表征 H \in R^{N x d}

    注意（严格复现/贴近标准 GIN）：
      - 不额外 add_self_loops；GINConv 内部通过 (1+eps)*x_i 处理 self 项。
    """

    def __init__(self, in_dim: int, hidden_dim: int, num_layers: int, dropout: float):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)

        self.lin0 = nn.Linear(self.in_dim, self.hidden_dim)
        self.convs = nn.ModuleList([GINConv(_mlp(self.hidden_dim), train_eps=True) for _ in range(self.num_layers)])

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if edge_index is None:
            edge_index = x.new_empty((2, 0), dtype=torch.long)
        if edge_index.dtype != torch.long:
            edge_index = edge_index.to(torch.long)

        h = self.lin0(x.to(torch.float))
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)

        for conv in self.convs:
            h = conv(h, edge_index)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)

        return h  # H


class HEALNet(nn.Module):
    """
    HEAL: Hypergraph-Enhanced DuAL Semi-supervised Graph Classification (ICML'24)

    对应论文模块：
      1) Hypergraph Structure Learning:    Λ = H W                (Eq.3)
      2) Hypergraph Convolution:
           E = Λ^T H
           R = σ(U E) + E                                    (Eq.4)
           S = Λ R                                            (Eq.5)
           s_G = Σ_i s_i                                      (Eq.6)
      3) Line Graph Convolution:
           A_L(i,j) = |e_i ∩ e_j| / |e_i ∪ e_j|               (Def.3)
           T = σ(Â_L R W)                                     (Eq.7)
           t_G = Σ_i t_i                                      (Eq.7)
      4) Supervised head:
           y_hat = MLP([s_G || t_G])                          (Eq.11)

    严格贴近论文定义的实现要点：
      - Λ 由 Eq.(3) 线性得到后，使用 ReLU 截断为非负 incidence 权重（不改变 shape）。
      - 线图 A_L 按 Def.(3) 的 hard-set Jaccard：先用 (Λ>0) 得到超边集合，再算 |∩|/|∪|。
      - Relational Consistency Loss (Eq.8-10) 在 baseline.py 中实现（memory bank/queue）。
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_classes: int,
        gnn_layers: int = 3,
        num_hyperedges: int = 32,  # k
        line_layers: int = 1,
        dropout: float = 0.5,
        eps: float = 1e-12,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_classes = int(num_classes)
        self.gnn_layers = int(gnn_layers)
        self.k = int(num_hyperedges)
        self.line_layers = int(line_layers)
        self.dropout = float(dropout)
        self.eps = float(eps)

        if self.k <= 0:
            raise ValueError(f"num_hyperedges(k) must be > 0, got {self.k}")
        if self.line_layers <= 0:
            raise ValueError(f"line_layers must be > 0, got {self.line_layers}")

        # GNN-based encoder
        self.encoder = GINNodeEncoder(self.in_dim, self.hidden_dim, num_layers=self.gnn_layers, dropout=self.dropout)

        # Hypergraph structure learning: Λ = H W  (Eq.3)
        self.hyper_w = nn.Linear(self.hidden_dim, self.k, bias=False)

        # Hypergraph convolution: U in Eq.(4)
        self.hyper_U = nn.Parameter(torch.empty(self.k, self.k))

        # Line-graph GCN weights (Eq.7): multiple layers -> Linear(d->d)
        self.line_lins = nn.ModuleList(
            [nn.Linear(self.hidden_dim, self.hidden_dim, bias=False) for _ in range(self.line_layers)]
        )

        # Classifier on concat([s_G||t_G]) (Eq.11)
        self.classifier = nn.Sequential(
            nn.Linear(2 * self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, self.num_classes),
        )

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.hyper_w.weight)
        nn.init.xavier_uniform_(self.hyper_U)
        for lin in self.line_lins:
            nn.init.xavier_uniform_(lin.weight)
        # classifier 用默认初始化即可

    def _norm_adj(self, A: torch.Tensor) -> torch.Tensor:
        """
        GCN symmetric normalization: Â = D^{-1/2} (A+I) D^{-1/2}
        """
        k = int(A.size(0))
        I = torch.eye(k, device=A.device, dtype=A.dtype)
        At = A + I
        deg = At.sum(dim=1).clamp_min(self.eps)
        inv_sqrt = deg.pow(-0.5)
        return inv_sqrt[:, None] * At * inv_sqrt[None, :]

    def _per_graph_heal(self, H_g: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        输入单个图的节点嵌入 H_g: [n,d]
        输出：
          s_g: [d]  (hypergraph branch graph embedding)
          t_g: [d]  (line-graph branch graph embedding)
        """
        d = int(H_g.size(1))

        # ----- Hypergraph structure learning (Eq.3) -----
        # Λ: [n,k]，不做 softmax（避免破坏多超边归属/交叠语义）
        # 用 ReLU 截断为非负 incidence 权重（不改变 shape）
        Lambda = self.hyper_w(H_g)            # [n,k]
        Lambda = F.relu(Lambda)              # [n,k]  non-negative

        # ----- Hypergraph convolution (Eq.4, Eq.5) -----
        # E = Λ^T H : [k,d]
        E = Lambda.transpose(0, 1) @ H_g      # [k,d]
        R = F.relu(self.hyper_U @ E) + E      # [k,d]  (Eq.4)
        S = Lambda @ R                        # [n,d]  (Eq.5)
        s_g = S.sum(dim=0)                    # [d]    (Eq.6)

        # ----- Line graph construction (Def.3) -----
        # hard-set incidence: I_{v,e} = 1(Λ_{v,e} > 0)
        Inc = (Lambda > 0).to(dtype=Lambda.dtype)   # [n,k]

        # inter(i,j)=|e_i ∩ e_j| = Σ_v I_vi I_vj
        inter = Inc.transpose(0, 1) @ Inc           # [k,k]
        size_e = Inc.sum(dim=0)                     # [k]
        # union(i,j)=|e_i ∪ e_j| = |e_i| + |e_j| - |∩|
        union = size_e[:, None] + size_e[None, :] - inter
        A = inter / union.clamp_min(self.eps)       # [k,k]  Jaccard weight
        A.fill_diagonal_(0.0)

        # ----- Line graph convolution (Eq.7) -----
        A_hat = self._norm_adj(A)                   # [k,k]
        X = R                                       # node feature on line graph: hyperedge embeddings

        for lin in self.line_lins:
            X = A_hat @ X
            X = lin(X)
            X = F.relu(X)
            X = F.dropout(X, p=self.dropout, training=self.training)

        t_g = X.sum(dim=0)                          # [d]

        assert s_g.shape == (d,)
        assert t_g.shape == (d,)
        return s_g, t_g

    def forward(self, data, return_embeddings: bool = False):
        """
        data: PyG Batch
        return:
          logits: [B,C]
          (optional) s: [B,d], t: [B,d]
        """
        x = data.x
        if x is None:
            raise ValueError("HEALNet requires node features data.x (use x_mode/degree/ones).")
        edge_index = data.edge_index
        batch = getattr(data, "batch", None)
        if batch is None:
            batch = x.new_zeros(x.size(0), dtype=torch.long)

        # 1) node embeddings H via GIN
        H = self.encoder(x, edge_index)  # [N,d]

        B = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        s_all = H.new_zeros((B, self.hidden_dim))
        t_all = H.new_zeros((B, self.hidden_dim))

        # 2) per-graph HEAL computations (Λ/R/S + line graph)
        for g in range(B):
            idx = (batch == g).nonzero(as_tuple=False).view(-1)
            if idx.numel() == 0:
                continue
            H_g = H.index_select(0, idx)  # [n_g,d]
            s_g, t_g = self._per_graph_heal(H_g)
            s_all[g] = s_g
            t_all[g] = t_g

        # 3) supervised head: concat([s||t]) -> logits
        ht = torch.cat([s_all, t_all], dim=-1)  # [B,2d]
        logits = self.classifier(ht)            # [B,C]

        if not return_embeddings:
            return logits
        return logits, s_all, t_all
