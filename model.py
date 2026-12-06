# model.py
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool
from torch_scatter import scatter_add, scatter_softmax


def dropout_incidence(
    src: torch.Tensor,
    dst: torch.Tensor,
    w: torch.Tensor,
    p: float,
    training: bool,
    keep_self: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if (not training) or p <= 0:
        return src, dst, w
    keep = torch.rand(src.size(0), device=src.device) > p
    if keep_self:
        # 当“自成员”满足 src==dst（ego/knn 都是这种对齐方式）时，确保自成员不被丢弃
        keep = keep | (src == dst)
    return src[keep], dst[keep], w[keep]


def _mutual_filter_pairs(row: torch.Tensor, col: torch.Tensor, vals: torch.Tensor, n: int):
    """
    修复点(7)：mutual 不再构造 n×n dense 邻接矩阵。
    用编码 row*n+col + searchsorted 判断 (col,row) 是否存在。
    """
    if row.numel() == 0:
        return row, col, vals

    n = int(n)
    code = row.to(torch.long) * n + col.to(torch.long)  # [E]
    code_sorted, _ = torch.sort(code)

    rev = col.to(torch.long) * n + row.to(torch.long)
    pos = torch.searchsorted(code_sorted, rev)

    E = int(code_sorted.numel())
    keep = pos < E
    if E > 0:
        pos = pos.clamp(max=E - 1)
        keep = keep & (code_sorted[pos] == rev)
    else:
        keep = keep & False

    return row[keep], col[keep], vals[keep]


@torch.no_grad()
def build_knn_incidence(
    h: torch.Tensor,
    batch: torch.Tensor,
    k: int,
    tau: Optional[float] = None,
    mutual: bool = False,
    chunk_size: int = 1024,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    修复点(7)：
      - chunked topk：避免为每张图构造完整 n×n 相似矩阵
      - mutual：不再用 dense adjacency

    kNN 相似超边：对每个节点 i 构造超边 e_i = {i} ∪ TopK(cos(h_i, h_j))
    incidence: (node=j, hyperedge=i)
    dst 的超边空间与 node id 对齐，所以 M = N
    """
    device = h.device
    N = h.size(0)
    num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
    chunk_size = int(chunk_size) if int(chunk_size) > 0 else 1024

    src_all = []
    dst_all = []
    w_all = []

    for g in range(num_graphs):
        idx = (batch == g).nonzero(as_tuple=False).view(-1)
        n = int(idx.numel())
        if n == 0:
            continue

        # self membership
        src_all.append(idx)
        dst_all.append(idx)
        w_all.append(torch.ones(n, device=device))

        if n <= 1 or k <= 0:
            continue

        k_eff = min(int(k), n - 1)
        feat = F.normalize(h[idx], p=2, dim=-1, eps=1e-12)  # [n,d]

        # chunked similarities + topk
        val_chunks = []
        nbr_chunks = []

        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            c = end - start
            fchunk = feat[start:end]  # [c,d]
            sim = fchunk @ feat.t()  # [c,n]

            # remove self (diagonal in this chunk)
            ar = torch.arange(c, device=device)
            sim[ar, (start + ar)] = -float("inf")

            v, nb = torch.topk(sim, k_eff, dim=-1)  # [c,k]
            val_chunks.append(v)
            nbr_chunks.append(nb)

        val = torch.cat(val_chunks, dim=0)  # [n,k]
        nbr = torch.cat(nbr_chunks, dim=0)  # [n,k]

        row = torch.arange(n, device=device).unsqueeze(1).expand(-1, k_eff).reshape(-1)  # anchor local
        col = nbr.reshape(-1)  # neighbor local
        vals = val.reshape(-1)

        if mutual:
            row, col, vals = _mutual_filter_pairs(row, col, vals, n=n)

        if tau is not None:
            keep = vals >= float(tau)
            row, col, vals = row[keep], col[keep], vals[keep]

        if row.numel() == 0:
            continue

        src_all.append(idx[col])
        dst_all.append(idx[row])
        w_all.append(F.relu(vals))

    if len(src_all) == 0:
        return (
            torch.empty((0,), dtype=torch.long, device=device),
            torch.empty((0,), dtype=torch.long, device=device),
            torch.empty((0,), dtype=torch.float, device=device),
        )

    src = torch.cat(src_all, dim=0).long()
    dst = torch.cat(dst_all, dim=0).long()
    w = torch.cat(w_all, dim=0).float()

    if src.numel() > 0:
        assert src.min() >= 0 and src.max() < N
        assert dst.min() >= 0 and dst.max() < N

    return src, dst, w


def scatter_mean(x: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    out = scatter_add(x, index, dim=0, dim_size=dim_size)
    ones = torch.ones((x.size(0),) + (1,) * (x.dim() - 1), device=x.device, dtype=x.dtype)
    cnt = scatter_add(ones, index, dim=0, dim_size=dim_size).clamp(min=1.0)
    return out / cnt


def masked_global_mean_pool(
    x: torch.Tensor,
    batch: torch.Tensor,
    mask: torch.Tensor,
    dim_size: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    x: [N,d]
    batch: [N] graph id
    mask: [N] bool
    return:
      out: [B,d] (invalid graphs -> zeros)
      valid: [B] bool
    """
    if dim_size is None:
        dim_size = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
    mask_f = mask.to(dtype=x.dtype).unsqueeze(-1)  # [N,1]
    sum_x = scatter_add(x * mask_f, batch, dim=0, dim_size=dim_size)  # [B,d]
    cnt = scatter_add(mask_f, batch, dim=0, dim_size=dim_size)  # [B,1]
    valid = cnt.squeeze(-1) > 0
    out = sum_x / cnt.clamp(min=1.0)
    out = out * valid.unsqueeze(-1).to(out.dtype)
    return out, valid


class FFN(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.0, mult: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, mult * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mult * dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HyperTwoStepAttn(nn.Module):
    """
    通用两步超图注意力：
      Node -> Hyperedge（超边内成员注意力）
      Hyperedge -> Node（节点对 incident 超边注意力）
    """

    def __init__(self, dim: int, heads: int = 4, attn_dropout: float = 0.0, lambda_w: float = 0.0):
        super().__init__()
        assert dim % heads == 0
        self.dim = dim
        self.heads = heads
        self.dh = dim // heads
        self.lambda_w = lambda_w
        self.attn_dropout = attn_dropout

        self.Wn = nn.Linear(dim, dim, bias=False)  # node key/value
        self.Qe = nn.Linear(dim, dim, bias=False)  # hyperedge query

        self.att_ne = nn.Parameter(torch.empty(heads, 2 * self.dh))

        self.We = nn.Linear(dim, dim, bias=False)  # hyperedge value
        self.Qn = nn.Linear(dim, dim, bias=False)  # node query
        self.att_en = nn.Parameter(torch.empty(heads, 2 * self.dh))

        self.out = nn.Linear(dim, dim, bias=False)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.Wn.weight)
        nn.init.xavier_uniform_(self.Qe.weight)
        nn.init.xavier_uniform_(self.We.weight)
        nn.init.xavier_uniform_(self.Qn.weight)
        nn.init.xavier_uniform_(self.out.weight)
        nn.init.xavier_uniform_(self.att_ne)
        nn.init.xavier_uniform_(self.att_en)

    def forward(
        self,
        h: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        w: Optional[torch.Tensor],
        num_hyperedges: int,
    ) -> torch.Tensor:
        N = h.size(0)
        M = int(num_hyperedges)

        if src.numel() == 0 or dst.numel() == 0 or M <= 0:
            return torch.zeros_like(h)

        x = self.Wn(h).view(N, self.heads, self.dh)  # [N,H,Dh]

        # initial hyperedge feature: mean of member node raw features
        e0 = scatter_mean(h[src], dst, dim_size=M)  # [M,d]
        q = self.Qe(e0).view(M, self.heads, self.dh)  # [M,H,Dh]

        x_src = x[src]  # [E,H,Dh]
        q_dst = q[dst]  # [E,H,Dh]

        cat = torch.cat([x_src, q_dst], dim=-1)  # [E,H,2Dh]
        score = (cat * self.att_ne).sum(dim=-1)  # [E,H]
        if (w is not None) and (self.lambda_w != 0.0):
            score = score + self.lambda_w * w.unsqueeze(-1)

        score = F.leaky_relu(score, 0.2)
        alpha = scatter_softmax(score, dst, dim=0, dim_size=M)  # softmax within hyperedge
        alpha = F.dropout(alpha, p=self.attn_dropout, training=self.training)

        z = scatter_add(alpha.unsqueeze(-1) * x_src, dst, dim=0, dim_size=M)  # [M,H,Dh]

        # Hyperedge -> Node
        v = self.We(z.reshape(M, self.dim)).view(M, self.heads, self.dh)  # [M,H,Dh]
        qn = self.Qn(h).view(N, self.heads, self.dh)  # [N,H,Dh]

        v_dst = v[dst]
        qn_src = qn[src]

        cat2 = torch.cat([v_dst, qn_src], dim=-1)
        score2 = (cat2 * self.att_en).sum(dim=-1)
        score2 = F.leaky_relu(score2, 0.2)
        beta = scatter_softmax(score2, src, dim=0, dim_size=N)  # softmax over incident hyperedges per node
        beta = F.dropout(beta, p=self.attn_dropout, training=self.training)

        m = scatter_add(beta.unsqueeze(-1) * v_dst, src, dim=0, dim_size=N)  # [N,H,Dh]
        m = self.out(m.reshape(N, self.dim))
        return m


class ViewFusion(nn.Module):
    """
    可插拔视图融合模块（支持双视图/多视图）：
      - concat:  [m1||m2||...||mV] -> Linear -> d
      - mlp:     [m1||...||mV] -> MLP -> d
      - attn:    q=h, k/v=mi 做跨视图注意力
      - gate:    node-wise 门控(每视图一个 MLP 打分，softmax 融合)
    """

    def __init__(
        self,
        dim: int,
        view_names: List[str],
        mode: str = "gate",  # gate | concat | attn | mlp
        hidden: Optional[int] = None,  # for mlp/gate
        dropout: float = 0.0,  # for mlp
        attn_dropout: float = 0.0,  # for attn
    ):
        super().__init__()
        assert mode in ("gate", "concat", "attn", "mlp")
        self.dim = int(dim)
        self.view_names = list(view_names)
        self.V = len(self.view_names)
        self.mode = mode
        self.attn_dropout = float(attn_dropout)

        if self.V <= 0:
            raise ValueError("ViewFusion requires at least one view.")

        if mode == "concat":
            self.proj = nn.Linear(self.dim * self.V, self.dim, bias=False)

        elif mode == "mlp":
            hdim = int(hidden) if (hidden is not None and hidden > 0) else self.dim
            self.mlp = nn.Sequential(
                nn.Linear(self.dim * self.V, hdim, bias=False),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hdim, self.dim, bias=False),
            )

        elif mode == "attn":
            self.Wq = nn.Linear(self.dim, self.dim, bias=False)
            self.Wk = nn.Linear(self.dim, self.dim, bias=False)
            self.Wv = nn.Linear(self.dim, self.dim, bias=False)
            self.Wo = nn.Linear(self.dim, self.dim, bias=False)

        elif mode == "gate":
            hdim = int(hidden) if (hidden is not None and hidden > 0) else self.dim
            self.gates = nn.ModuleDict(
                {
                    name: nn.Sequential(
                        nn.Linear(self.dim, hdim),
                        nn.ReLU(),
                        nn.Linear(hdim, 1),
                    )
                    for name in self.view_names
                }
            )

    def forward(
        self,
        msgs: List[torch.Tensor],  # list of [N,d], order aligns with view_names
        h: Optional[torch.Tensor] = None,  # [N,d], needed for attn
        valid_mask: Optional[torch.Tensor] = None,  # [N,V] bool
    ) -> torch.Tensor:
        assert len(msgs) == self.V
        N = msgs[0].size(0)

        M = torch.stack(msgs, dim=1)  # [N,V,d]

        if valid_mask is None:
            valid_mask = torch.ones((N, self.V), dtype=torch.bool, device=M.device)
        else:
            valid_mask = valid_mask.to(dtype=torch.bool, device=M.device)

        any_valid = valid_mask.any(dim=-1, keepdim=True).to(dtype=M.dtype)  # [N,1]

        if self.mode == "concat":
            x = M.reshape(N, self.V * self.dim)
            out = self.proj(x)
            return out * any_valid

        if self.mode == "mlp":
            x = M.reshape(N, self.V * self.dim)
            out = self.mlp(x)
            return out * any_valid

        if self.mode == "gate":
            scores = []
            for i, name in enumerate(self.view_names):
                s = self.gates[name](msgs[i])  # [N,1]
                scores.append(s)
            S = torch.cat(scores, dim=-1)  # [N,V]
            S = S.masked_fill(~valid_mask, -1e9)
            A = torch.softmax(S, dim=-1)  # [N,V]
            out = (A.unsqueeze(-1) * M).sum(dim=1)  # [N,d]
            return out * any_valid

        # attn
        if h is None:
            raise ValueError("Fusion mode 'attn' requires h (node states) as query.")
        q = self.Wq(h)  # [N,d]
        K = self.Wk(M)  # [N,V,d]
        Vv = self.Wv(M)  # [N,V,d]
        S = (q.unsqueeze(1) * K).sum(dim=-1) / math.sqrt(self.dim)  # [N,V]
        S = S.masked_fill(~valid_mask, -1e9)
        A = torch.softmax(S, dim=-1)  # [N,V]
        A = F.dropout(A, p=self.attn_dropout, training=self.training)
        out = (A.unsqueeze(-1) * Vv).sum(dim=1)  # [N,d]
        out = self.Wo(out)
        return out * any_valid


class MultiViewHyperLayer(nn.Module):
    """
    多视图超图层：每个 view 做两步超图注意力，然后用 fusion 融合。
    本项目仅保留 ego、knn 双视图。
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        dropout: float,
        attn_dropout: float,
        incidence_dropout: float,
        lambda_knn: float,
        active_view_names: List[str],
        fusion: str = "gate",  # gate|concat|attn|mlp
        fusion_hidden: Optional[int] = None,  # for mlp/gate
        dropout_views: Optional[List[str]] = None,  # which view incidence to dropout (typically ['knn'])
    ):
        super().__init__()
        self.dim = dim
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = FFN(dim, dropout=dropout)

        self.incidence_dropout = float(incidence_dropout)
        self.dropout_views = set(dropout_views or ["knn"])

        self.active_view_names = list(active_view_names)

        # 仅允许 ego / knn
        allowed = {"ego", "knn"}
        bad = [v for v in self.active_view_names if v not in allowed]
        if bad:
            raise ValueError(f"Unsupported views in MultiViewHyperLayer: {bad}. Allowed: {sorted(allowed)}")

        self.view_modules = nn.ModuleDict(
            {
                "ego": HyperTwoStepAttn(dim, heads=heads, attn_dropout=attn_dropout, lambda_w=0.0),
                "knn": HyperTwoStepAttn(dim, heads=heads, attn_dropout=attn_dropout, lambda_w=lambda_knn),
            }
        )

        self.fusion = ViewFusion(
            dim=dim,
            view_names=self.active_view_names,
            mode=fusion,
            hidden=fusion_hidden,
            dropout=dropout,
            attn_dropout=attn_dropout,
        )

    def forward(
        self,
        h: torch.Tensor,
        incidences: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]],
        return_view: bool = False,
    ):
        N = h.size(0)

        msgs: List[torch.Tensor] = []
        masks: List[torch.Tensor] = []

        for name in self.active_view_names:
            if name not in incidences:
                msgs.append(torch.zeros_like(h))
                masks.append(torch.zeros((N,), dtype=torch.bool, device=h.device))
                continue

            src, dst, w, M = incidences[name]
            if src.numel() == 0 or M <= 0:
                msgs.append(torch.zeros_like(h))
                masks.append(torch.zeros((N,), dtype=torch.bool, device=h.device))
                continue

            if self.training and (name in self.dropout_views) and self.incidence_dropout > 0:
                src, dst, w = dropout_incidence(src, dst, w, p=self.incidence_dropout, training=True, keep_self=True)

            m = self.view_modules[name](h, src, dst, w, num_hyperedges=M)

            node_has = torch.zeros((N,), dtype=torch.bool, device=h.device)
            node_has[src] = True

            msgs.append(m)
            masks.append(node_has)

        valid_mask = torch.stack(masks, dim=-1)  # [N,V]
        m_fused = self.fusion(msgs, h=h, valid_mask=valid_mask)

        h_out = self.norm1(h + self.dropout(m_fused))
        h_out = self.norm2(h_out + self.dropout(self.ffn(h_out)))

        if return_view:
            view_info = {
                "msgs": msgs,  # list([N,d])
                "masks": masks,  # list([N])
            }
            return h_out, view_info

        return h_out


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, proj_dim: int, hidden_dim: Optional[int] = None):
        super().__init__()
        h = int(hidden_dim) if (hidden_dim is not None and hidden_dim > 0) else int(in_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, h, bias=False),
            nn.ReLU(),
            nn.Linear(h, proj_dim, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultiViewGraphContrastive(nn.Module):
    """
    多视图图级对比学习（InfoNCE, in-batch negatives）：
      对每对视图 (vi, vj):
        loss = 1/2 [ CE( zi @ zj^T / T, diag ) + CE( zj @ zi^T / T, diag ) ]
      对所有 pairs 取平均
    """

    def __init__(
        self,
        dim: int,
        view_names: List[str],
        proj_dim: Optional[int] = 128,
        temperature: float = 0.2,
    ):
        super().__init__()
        self.view_names = list(view_names)
        self.temperature = float(temperature)

        if proj_dim is None or proj_dim <= 0:
            proj_dim = dim
        proj_dim = int(proj_dim)

        self.projector = ProjectionHead(dim, proj_dim) if proj_dim != dim else nn.Identity()

    def forward(
        self,
        g_views: List[torch.Tensor],  # list of [B,d]
        valid_views: List[torch.Tensor],  # list of [B] bool
    ) -> Tuple[torch.Tensor, Dict]:
        device = g_views[0].device
        V = len(g_views)

        if V < 2:
            return torch.zeros((), device=device), {"pairs": 0}

        z = []
        for gv in g_views:
            zv = self.projector(gv)
            zv = F.normalize(zv, dim=-1, eps=1e-12)
            z.append(zv)

        losses = []
        used_pairs = 0
        used_graphs_total = 0

        for i in range(V):
            for j in range(i + 1, V):
                idx = valid_views[i] & valid_views[j]
                m = int(idx.sum().item())
                if m < 2:
                    continue

                zi = z[i][idx]  # [m,d]
                zj = z[j][idx]  # [m,d]

                logits = (zi @ zj.t()) / self.temperature  # [m,m]
                labels = torch.arange(m, device=device)

                loss_ij = F.cross_entropy(logits, labels)
                loss_ji = F.cross_entropy(logits.t(), labels)
                losses.append(0.5 * (loss_ij + loss_ji))

                used_pairs += 1
                used_graphs_total += m

        if used_pairs == 0:
            return torch.zeros((), device=device), {"pairs": 0}

        loss = torch.stack(losses, dim=0).mean()
        stats = {
            "pairs": used_pairs,
            "avg_valid_graphs_per_pair": used_graphs_total / max(1, used_pairs),
        }
        return loss, stats


class MultiViewHypergraphNet(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: Optional[int] = None,  # (6) 支持多任务：out_dim = num_classes 或 num_tasks
        num_classes: Optional[int] = None,  # 兼容旧字段
        layers: int = 4,
        heads: int = 4,
        views: Optional[List[str]] = None,  # ['ego','knn']
        # kNN
        k: int = 2,
        knn_tau: Optional[float] = None,
        knn_mutual: bool = False,
        knn_mode: str = "static",  # static | layer
        lambda_knn: float = 1.0,
        knn_chunk_size: int = 1024,  # (7) chunked knn
        # fusion
        fusion: str = "gate",  # gate|concat|attn|mlp
        fusion_hidden: Optional[int] = None,  # for mlp/gate
        # contrastive learning
        cl: str = "none",  # none | mv_gcl
        cl_temp: float = 0.2,
        cl_proj_dim: int = 128,
        cl_source: str = "msg",  # msg | h+msg
        cl_from: str = "last",  # last (implemented)
        # regularization
        dropout: float = 0.5,
        attn_dropout: float = 0.1,
        incidence_dropout: float = 0.2,
    ):
        super().__init__()
        assert knn_mode in ("static", "layer")
        assert fusion in ("gate", "concat", "attn", "mlp")
        assert cl in ("none", "mv_gcl")
        assert cl_source in ("msg", "h+msg")
        assert cl_from in ("last",)

        if out_dim is None:
            if num_classes is None:
                raise ValueError("Either out_dim or num_classes must be provided.")
            out_dim = int(num_classes)
        self.out_dim = int(out_dim)

        self.k = int(k)
        self.knn_tau = knn_tau
        self.knn_mutual = bool(knn_mutual)
        self.knn_mode = knn_mode
        self.knn_chunk_size = int(knn_chunk_size) if int(knn_chunk_size) > 0 else 1024

        self.views = views or ["ego", "knn"]
        allowed = {"ego", "knn"}
        bad = [v for v in self.views if v not in allowed]
        if bad:
            raise ValueError(f"Unsupported views in MultiViewHypergraphNet: {bad}. Allowed: {sorted(allowed)}")

        self.cl = cl
        self.cl_source = cl_source
        self.cl_from = cl_from

        self.embed = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.layers = nn.ModuleList(
            [
                MultiViewHyperLayer(
                    dim=hidden_dim,
                    heads=heads,
                    dropout=dropout,
                    attn_dropout=attn_dropout,
                    incidence_dropout=incidence_dropout,
                    lambda_knn=lambda_knn,
                    active_view_names=self.views,
                    fusion=fusion,
                    fusion_hidden=fusion_hidden,
                    dropout_views=["knn"],
                )
                for _ in range(layers)
            ]
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * (layers + 1), hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.out_dim),
        )

        if self.cl == "mv_gcl":
            self.contrastive = MultiViewGraphContrastive(
                dim=hidden_dim,
                view_names=self.views,
                proj_dim=cl_proj_dim,
                temperature=cl_temp,
            )
        else:
            self.contrastive = None

    @staticmethod
    def _pack_incidence(index_2xe: torch.Tensor, w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        src = index_2xe[0].long()
        dst = index_2xe[1].long()
        if dst.numel() == 0:
            M = 0
        else:
            M = int(dst.max().item()) + 1
        return src, dst, w.float(), M

    def forward(self, data, return_aux: bool = False):
        x = data.x
        if x is None:
            raise ValueError("data.x is None. Please preprocess with node features (e.g., LocalDegreeProfile).")
        x = x.float()

        batch = data.batch
        N = int(data.num_nodes)
        B = int(data.num_graphs)

        h = self.embed(x)

        incidences: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = {}

        if "ego" in self.views:
            incidences["ego"] = self._pack_incidence(data.inc_ego_index, data.inc_ego_w)

        if "knn" in self.views and self.knn_mode == "static":
            src_k, dst_k, w_k = build_knn_incidence(
                h.detach(),
                batch,
                k=self.k,
                tau=self.knn_tau,
                mutual=self.knn_mutual,
                chunk_size=self.knn_chunk_size,
            )
            incidences["knn"] = (src_k, dst_k, w_k, N)  # M=N

        g_list = [global_mean_pool(h, batch)]

        want_cl = return_aux and (self.contrastive is not None)
        last_view_info = None
        last_h_in = None

        for li, layer in enumerate(self.layers):
            if "knn" in self.views and self.knn_mode == "layer":
                src_k, dst_k, w_k = build_knn_incidence(
                    h.detach(),
                    batch,
                    k=self.k,
                    tau=self.knn_tau,
                    mutual=self.knn_mutual,
                    chunk_size=self.knn_chunk_size,
                )
                incidences["knn"] = (src_k, dst_k, w_k, N)

            is_last = li == len(self.layers) - 1

            if want_cl and self.cl_from == "last" and is_last:
                last_h_in = h
                h, last_view_info = layer(h, incidences, return_view=True)
            else:
                h = layer(h, incidences)

            g_list.append(global_mean_pool(h, batch))

        hg = torch.cat(g_list, dim=-1)
        logits = self.classifier(hg)

        if not return_aux:
            return logits

        aux: Dict = {}

        if want_cl:
            # build per-view graph embeddings from last layer's per-view msgs
            assert last_view_info is not None and last_h_in is not None

            msgs: List[torch.Tensor] = last_view_info["msgs"]
            masks: List[torch.Tensor] = last_view_info["masks"]
            assert len(msgs) == len(self.views) == len(masks)

            g_views: List[torch.Tensor] = []
            valid_views: List[torch.Tensor] = []

            for mv, mk in zip(msgs, masks):
                if self.cl_source == "msg":
                    xv = mv
                else:  # "h+msg"
                    xv = last_h_in + mv
                gv, valid = masked_global_mean_pool(xv, batch, mk, dim_size=B)
                g_views.append(gv)
                valid_views.append(valid)

            cl_loss, cl_stats = self.contrastive(g_views, valid_views)
            aux["cl_loss"] = cl_loss
            aux["cl_stats"] = cl_stats
        else:
            aux["cl_loss"] = torch.zeros((), device=logits.device)
            aux["cl_stats"] = {"pairs": 0}

        return logits, aux