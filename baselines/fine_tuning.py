# baselines/fine_tuning.py
from __future__ import annotations

from typing import List, Optional, Literal, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GINConv, GCNConv, global_add_pool, global_mean_pool
from torch_geometric.utils import add_self_loops


OracleMethod = Literal["avg", "sgb"]


def _logit(p: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    p = p.clamp(eps, 1.0 - eps)
    return torch.log(p) - torch.log1p(-p)


def _symmetrize(mat: torch.Tensor) -> torch.Tensor:
    return 0.5 * (mat + mat.transpose(-1, -2))


def dense_adj_from_edge_index(
    edge_index: torch.Tensor,
    num_nodes: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    make_undirected: bool = True,
    remove_self_loops: bool = True,
) -> torch.Tensor:
    """
    将 PyG edge_index 转为 dense adjacency (num_nodes x num_nodes)。
    """
    A = torch.zeros((num_nodes, num_nodes), device=device, dtype=dtype)
    if edge_index is None or edge_index.numel() == 0 or num_nodes <= 0:
        return A

    src = edge_index[0].to(device)
    dst = edge_index[1].to(device)
    A[src, dst] = 1.0
    if make_undirected:
        A[dst, src] = 1.0

    if remove_self_loops:
        A.fill_diagonal_(0.0)
    return A


def degree_sort_adj(A: torch.Tensor) -> torch.Tensor:
    """
    按节点度数降序对 adjacency 做 permute（论文中用于结构感知对齐/初始化）。
    """
    if A.numel() == 0:
        return A
    deg = A.sum(dim=1)
    perm = torch.argsort(deg, descending=True)
    return A.index_select(0, perm).index_select(1, perm)


def resize_square_matrix(A: torch.Tensor, out_size: int) -> torch.Tensor:
    """
    将 NxN 矩阵 resize 到 out_size x out_size（用 bilinear 插值，输出在 [0,1] 附近）。
    """
    n = int(A.size(0))
    if n == out_size:
        return A
    if n <= 0:
        return A.new_zeros((out_size, out_size))

    x = A.to(torch.float32)[None, None, :, :]  # [1,1,n,n]
    y = F.interpolate(x, size=(out_size, out_size), mode="bilinear", align_corners=False)
    return y[0, 0]


def _uniform_measure(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.full((n,), 1.0 / max(1, n), device=device, dtype=dtype)


def sinkhorn(
    a: torch.Tensor,  # [n]
    b: torch.Tensor,  # [m]
    cost: torch.Tensor,  # [n,m]
    epsilon: float = 5e-2,
    max_iter: int = 50,
) -> torch.Tensor:
    """
    熵正则 OT 的 Sinkhorn 迭代，返回耦合 T（n x m），满足 T 近似具有边缘分布 a,b。
    注意：这里用于 GW 的内层 OT（小矩阵场景）。
    """
    # 简单稳定化：cost 平移不影响最优耦合（仅改变K的整体缩放）
    cost = cost - cost.min()
    K = torch.exp(-cost / max(1e-12, float(epsilon))).clamp_min(1e-12)  # [n,m]

    u = torch.ones_like(a)
    v = torch.ones_like(b)

    for _ in range(int(max_iter)):
        Kv = K @ v
        u = a / Kv.clamp_min(1e-16)
        KTu = K.transpose(0, 1) @ u
        v = b / KTu.clamp_min(1e-16)

    T = (u[:, None] * K) * v[None, :]
    return T


def entropic_gw_coupling(
    C1: torch.Tensor,  # [n,n]
    C2: torch.Tensor,  # [m,m]
    a: torch.Tensor,   # [n]
    b: torch.Tensor,   # [m]
    epsilon: float = 5e-2,
    gw_iters: int = 10,
    sinkhorn_iters: int = 50,
    init_T: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    经典 entropic GW（平方损失）迭代：交替线性化 + Sinkhorn。
    用于：
      - oracle graphon barycenter 的近似（sgb）
      - 训练时给定 (W, W_hat) 求 transport plan T（可 no_grad/detach）
    """
    n = int(C1.size(0))
    m = int(C2.size(0))
    if n <= 0 or m <= 0:
        return C1.new_zeros((n, m))

    # 初始化耦合
    if init_T is None:
        T = a[:, None] * b[None, :]
    else:
        T = init_T

    # 常数项（与T无关）
    constC1 = (C1 * C1) @ a  # [n]
    constC2 = (C2 * C2) @ b  # [m]

    for _ in range(int(gw_iters)):
        # 线性化后的 cost 矩阵：M = constC1[:,None] + constC2[None,:] - 2*C1*T*C2^T
        cross = C1 @ T @ C2.transpose(0, 1)  # [n,m]
        M = constC1[:, None] + constC2[None, :] - 2.0 * cross
        T = sinkhorn(a, b, M, epsilon=epsilon, max_iter=sinkhorn_iters)

    return T


def gw_objective_squared(
    C1: torch.Tensor,  # [n,n]
    C2: torch.Tensor,  # [m,m]
    a: torch.Tensor,   # [n]
    b: torch.Tensor,   # [m]
    T: torch.Tensor,   # [n,m]
) -> torch.Tensor:
    """
    GW 目标（平方损失）的高效计算：
      GW(T) = sum_{i,k,j,l} (C1_{i,k} - C2_{j,l})^2 T_{i,j} T_{k,l}
            = const1 + const2 - 2 * sum_{i,j} (C1*T*C2^T)_{i,j} * T_{i,j}
    """
    const1 = (C1 * C1 * (a[:, None] * a[None, :])).sum()
    const2 = (C2 * C2 * (b[:, None] * b[None, :])).sum()
    cross = (C1 @ T @ C2.transpose(0, 1)) * T
    return const1 + const2 - 2.0 * cross.sum()


@torch.no_grad()
def estimate_oracle_graphon(
    graphs: List,
    size: int,
    method: OracleMethod = "avg",
    device: Optional[torch.device] = None,
    # avg / sgb 通用
    make_undirected: bool = True,
    # sgb 专用
    outer_iters: int = 10,
    gw_epsilon: float = 5e-2,
    gw_iters: int = 10,
    sinkhorn_iters: int = 50,
) -> torch.Tensor:
    """
    估计 oracle graphon W (D x D)，用于 G-TUNING 的辅助损失。

    method:
      - "avg": (快) 对每个图：A -> degree-sort -> resize(D) -> 平均
      - "sgb": (慢) 基于 entropic GW 的 barycenter 近似（贴近论文 SGB 思路）
    """
    if size <= 0:
        raise ValueError(f"oracle graphon size must be > 0, got {size}")
    if len(graphs) == 0:
        raise ValueError("graphs list is empty, cannot estimate oracle graphon.")

    if device is None:
        device = torch.device("cpu")

    D = int(size)
    dtype = torch.float32

    if method == "avg":
        acc = torch.zeros((D, D), device=device, dtype=dtype)
        cnt = 0
        for g in graphs:
            n = int(g.num_nodes)
            if n <= 0:
                continue
            A = dense_adj_from_edge_index(
                g.edge_index,
                num_nodes=n,
                device=device,
                dtype=dtype,
                make_undirected=make_undirected,
                remove_self_loops=True,
            )
            A = degree_sort_adj(A)
            A = resize_square_matrix(A, D)
            A = _symmetrize(A).clamp(0.0, 1.0)
            acc += A
            cnt += 1

        if cnt == 0:
            return torch.zeros((D, D), device=device, dtype=dtype)
        W = (acc / float(cnt)).clamp(0.0, 1.0)
        W = _symmetrize(W)
        return W

    if method != "sgb":
        raise ValueError(f"Unknown oracle method: {method}")

    # ---- sgb: barycenter 近似 ----
    As: List[torch.Tensor] = []
    mus: List[torch.Tensor] = []

    for g in graphs:
        n = int(g.num_nodes)
        if n <= 0:
            continue
        A = dense_adj_from_edge_index(
            g.edge_index,
            num_nodes=n,
            device=device,
            dtype=dtype,
            make_undirected=make_undirected,
            remove_self_loops=True,
        )
        A = _symmetrize(A)
        A = A.clamp(0.0, 1.0)

        deg = A.sum(dim=1)
        s = float(deg.sum().item())
        if s <= 0:
            mu = _uniform_measure(n, device=device, dtype=dtype)
        else:
            mu = (deg / s).clamp_min(0.0)
            mu = mu / mu.sum().clamp_min(1e-16)

        As.append(A)
        mus.append(mu)

    if len(As) == 0:
        return torch.zeros((D, D), device=device, dtype=dtype)

    # µW：合并并排序 normalized degree，再插值得到长度 D 的分布
    merged = torch.cat(mus, dim=0)  # 每个 mu 已经 sum=1，因此 merged.sum = #graphs
    merged = torch.sort(merged).values
    merged_1d = merged[None, None, :]  # [1,1,L]
    muW = F.interpolate(merged_1d, size=D, mode="linear", align_corners=False)[0, 0]
    muW = muW.clamp_min(1e-12)
    muW = muW / muW.sum().clamp_min(1e-16)  # sum=1

    # 初始化 W
    W = torch.rand((D, D), device=device, dtype=dtype)
    W = _symmetrize(W).clamp(0.0, 1.0)
    W.fill_diagonal_(0.0)

    denom = (muW[:, None] * muW[None, :]).clamp_min(1e-16)  # [D,D]

    for _ in range(int(outer_iters)):
        sum_proj = torch.zeros((D, D), device=device, dtype=dtype)
        for A, mu in zip(As, mus):
            # 求 T: (n x D)
            T = entropic_gw_coupling(
                C1=A,
                C2=W,
                a=mu,
                b=muW,
                epsilon=gw_epsilon,
                gw_iters=gw_iters,
                sinkhorn_iters=sinkhorn_iters,
                init_T=None,
            )
            sum_proj += T.transpose(0, 1) @ A @ T  # [D,D]

        W_new = (sum_proj / float(len(As))) / denom
        W_new = _symmetrize(W_new).clamp(0.0, 1.0)
        W_new.fill_diagonal_(0.0)
        W = W_new

    return W


def _make_mlp(hidden_dim: int, mlp_ratio: float, dropout: float) -> nn.Sequential:
    inner = max(1, int(hidden_dim * mlp_ratio))
    return nn.Sequential(
        nn.Linear(hidden_dim, inner),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(inner, hidden_dim),
    )


class GINEncoder(nn.Module):
    """
    简洁 GIN encoder：输出每层节点表示，用于：
      - 图分类 readout/jk
      - G-TUNING 的 H（最后一层节点表征）
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
        mlp_ratio: float = 2.0,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)

        self.node_encoder = nn.Linear(int(in_dim), self.hidden_dim)

        self.convs = nn.ModuleList()
        for _ in range(self.num_layers):
            mlp = _make_mlp(self.hidden_dim, mlp_ratio=mlp_ratio, dropout=dropout)
            self.convs.append(GINConv(nn=mlp, train_eps=True))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> List[torch.Tensor]:
        N = int(x.size(0))
        # GINConv 不默认加自环，这里加上，避免无边图退化
        edge_index2, _ = add_self_loops(edge_index, num_nodes=N)

        h = self.node_encoder(x.to(torch.float))
        h = F.dropout(h, p=self.dropout, training=self.training)

        hs = [h]  # l=0
        for conv in self.convs:
            h = conv(h, edge_index2)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            hs.append(h)

        return hs  # len = num_layers + 1


class GraphonCoeffEncoder(nn.Module):
    """
    论文 Eq.(9)：α = Ψ(A, H)
    这里用一个小 GCN 对 node embedding 做结构聚合，再 pool 得到 graph embedding，输出 bases 系数 α（softmax）。
    """

    def __init__(
        self,
        hidden_dim: int,
        num_bases: int,
        num_layers: int = 2,
        dropout: float = 0.1,
        readout: str = "sum",
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_bases = int(num_bases)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.readout = str(readout)

        self.convs = nn.ModuleList([GCNConv(self.hidden_dim, self.hidden_dim) for _ in range(self.num_layers)])
        self.lin = nn.Linear(self.hidden_dim, self.num_bases)

    def _pool(self, h: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        if self.readout == "mean":
            return global_mean_pool(h, batch)
        return global_add_pool(h, batch)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        x = h
        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        g = self._pool(x, batch)  # [B, hidden_dim]
        alpha = torch.softmax(self.lin(g), dim=-1)  # [B, C], sum=1
        return alpha


class GTuningNet(nn.Module):
    """
    G-TUNING（论文 Sec.4）用于图分类的实现（不依赖预训练也可用）：

      L = L_task + λ * L_GW(W_oracle, W_hat)

    - W_hat = Σ_k α_k B_k （graphon bases 线性组合，论文 Eq.(10)）
    - α = Ψ(A, H) （论文 Eq.(9)）
    - L_GW：Gromov-Wasserstein discrepancy（平方损失的 entropic 近似）
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_classes: int,
        num_layers: int = 4,
        dropout: float = 0.5,
        readout: str = "sum",
        jk: str = "concat",
        # G-TUNING 超参
        gt_num_bases: int = 32,   # C
        gt_basis_size: int = 30,  # M
        gt_oracle_size: int = 50, # D（仅用于检查/提示）
        gt_coeff_gnn_layers: int = 2,
        gt_mlp_ratio: float = 2.0,
        # GW 求解超参
        gw_epsilon: float = 5e-2,
        gw_iters: int = 8,
        sinkhorn_iters: int = 50,
        detach_transport: bool = True,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.readout = str(readout)
        self.jk = str(jk)

        self.gt_num_bases = int(gt_num_bases)
        self.gt_basis_size = int(gt_basis_size)
        self.gt_oracle_size = int(gt_oracle_size)

        self.gw_epsilon = float(gw_epsilon)
        self.gw_iters = int(gw_iters)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.detach_transport = bool(detach_transport)

        # Backbone encoder Φ（这里用 GIN）
        self.encoder = GINEncoder(
            in_dim=in_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            dropout=self.dropout,
            mlp_ratio=gt_mlp_ratio,
        )

        out_dim = self.hidden_dim * (self.num_layers + 1) if self.jk == "concat" else self.hidden_dim
        self.classifier = nn.Sequential(
            nn.Linear(out_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, int(num_classes)),
        )

        # Graphon coeff encoder Ψ(A,H) -> α
        self.coeff_encoder = GraphonCoeffEncoder(
            hidden_dim=self.hidden_dim,
            num_bases=self.gt_num_bases,
            num_layers=gt_coeff_gnn_layers,
            dropout=self.dropout,
            readout=self.readout,
        )

        # Learnable bases：参数化为 logits，再 sigmoid 到 [0,1]
        self.bases_logits = nn.Parameter(torch.empty(self.gt_num_bases, self.gt_basis_size, self.gt_basis_size))
        nn.init.normal_(self.bases_logits, mean=0.0, std=0.02)

        # Oracle graphon buffer（训练前由 set_oracle_graphon 注入）
        self.register_buffer("oracle_graphon", torch.empty(0), persistent=False)
        self.register_buffer("oracle_measure", torch.empty(0), persistent=False)  # uniform a
        self.register_buffer("oracle_const1", torch.empty(0), persistent=False)   # const1 for oracle

    def _pool(self, h: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        if self.readout == "mean":
            return global_mean_pool(h, batch)
        return global_add_pool(h, batch)

    def _get_bases(self) -> torch.Tensor:
        B = torch.sigmoid(self.bases_logits)  # [C,M,M] in (0,1)
        B = _symmetrize(B)
        return B

    @torch.no_grad()
    def init_bases_from_graphs(self, graphs: List, seed: int = 0) -> None:
        """
        论文 Sec.4.3：结构感知初始化 bases：
          随机挑下游图 -> 度排序 -> resize 到 M -> 作为 basis 初值
        """
        if len(graphs) == 0:
            return

        device = self.bases_logits.device
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))

        for k in range(self.gt_num_bases):
            gi = int(torch.randint(low=0, high=len(graphs), size=(1,), generator=gen).item())
            g = graphs[gi]
            n = int(g.num_nodes)
            if n <= 0:
                continue

            A = dense_adj_from_edge_index(
                g.edge_index,
                num_nodes=n,
                device=device,
                dtype=torch.float32,
                make_undirected=True,
                remove_self_loops=True,
            )
            A = degree_sort_adj(A)
            A = resize_square_matrix(A, self.gt_basis_size)
            A = _symmetrize(A).clamp(0.0, 1.0)

            # bases_logits = logit(A)
            self.bases_logits.data[k].copy_(_logit(A))

    @torch.no_grad()
    def set_oracle_graphon(self, W: torch.Tensor) -> None:
        """
        注入 oracle graphon（D x D），并预计算 uniform measure 与 const1。
        """
        if W.dim() != 2 or W.size(0) != W.size(1):
            raise ValueError(f"Oracle graphon must be square [D,D], got {tuple(W.shape)}")

        device = next(self.parameters()).device
        W = W.to(device=device, dtype=torch.float32)
        W = _symmetrize(W).clamp(0.0, 1.0)
        W.fill_diagonal_(0.0)

        D = int(W.size(0))
        a = _uniform_measure(D, device=device, dtype=W.dtype)
        const1 = (W * W * (a[:, None] * a[None, :])).sum()

        self.oracle_graphon = W
        self.oracle_measure = a
        self.oracle_const1 = const1

    def forward(self, data) -> torch.Tensor:
        """
        只返回 logits（用于 val/eval）。
        """
        x = data.x
        edge_index = data.edge_index
        batch = getattr(data, "batch", None)
        if batch is None:
            batch = x.new_zeros(x.size(0), dtype=torch.long)

        hs = self.encoder(x, edge_index)  # list of [N,hidden]
        readouts = [self._pool(h, batch) for h in hs]  # l=0..L

        if self.jk == "concat":
            g = torch.cat(readouts, dim=-1)
        else:
            g = readouts[-1]

        logits = self.classifier(g)
        return logits

    def forward_with_aux(self, data) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        训练时使用：返回 (logits, aux_loss)，其中 aux_loss = L_GW(W, W_hat)。
        """
        if self.oracle_graphon.numel() == 0:
            raise RuntimeError("oracle_graphon is not set. Call model.set_oracle_graphon(W) before training.")

        x = data.x
        edge_index = data.edge_index
        batch = getattr(data, "batch", None)
        if batch is None:
            batch = x.new_zeros(x.size(0), dtype=torch.long)

        # backbone encode
        hs = self.encoder(x, edge_index)
        h_last = hs[-1]

        # task logits
        readouts = [self._pool(h, batch) for h in hs]
        g = torch.cat(readouts, dim=-1) if self.jk == "concat" else readouts[-1]
        logits = self.classifier(g)

        # α = Ψ(A,H)
        alpha = self.coeff_encoder(h_last, edge_index, batch)  # [B,C]

        # W_hat = Σ α_k B_k
        bases = self._get_bases()  # [C,M,M]
        W_hat = torch.einsum("bc,cmn->bmn", alpha, bases)  # [B,M,M]
        W_hat = _symmetrize(W_hat).clamp(0.0, 1.0)
        W_hat.diagonal(dim1=-2, dim2=-1).zero_()

        aux = self._gw_loss_batch(W_hat)
        return logits, aux

    def _gw_loss_batch(self, W_hat: torch.Tensor) -> torch.Tensor:
        """
        对 batch 内每个图算 GW(W_oracle, W_hat[b]) 并取平均。
        """
        W = self.oracle_graphon
        a = self.oracle_measure
        const1 = self.oracle_const1

        B = int(W_hat.size(0))
        M = int(W_hat.size(1))
        b = _uniform_measure(M, device=W_hat.device, dtype=W_hat.dtype)

        losses: List[torch.Tensor] = []

        for i in range(B):
            C2 = W_hat[i]

            if self.detach_transport:
                with torch.no_grad():
                    T = entropic_gw_coupling(
                        C1=W,
                        C2=C2,
                        a=a,
                        b=b,
                        epsilon=self.gw_epsilon,
                        gw_iters=self.gw_iters,
                        sinkhorn_iters=self.sinkhorn_iters,
                    )
                T = T.detach()
            else:
                T = entropic_gw_coupling(
                    C1=W,
                    C2=C2,
                    a=a,
                    b=b,
                    epsilon=self.gw_epsilon,
                    gw_iters=self.gw_iters,
                    sinkhorn_iters=self.sinkhorn_iters,
                )

            # objective（对 C2 可求导；若 detach_transport=True，则 T 固定，符合论文“fix T optimize W_hat”）
            const2 = (C2 * C2 * (b[:, None] * b[None, :])).sum()
            cross = (W @ T @ C2.transpose(0, 1)) * T
            loss_i = const1 + const2 - 2.0 * cross.sum()
            losses.append(loss_i)

        return torch.stack(losses, dim=0).mean()