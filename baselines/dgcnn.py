# dgcnn.py
from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import add_self_loops, degree


def _stable_argsort(x: torch.Tensor, descending: bool = True) -> torch.Tensor:
    """
    尽量使用 stable argsort；若 PyTorch 版本不支持 stable，则用极小扰动实现确定性 tie-break。
    """
    try:
        return torch.argsort(x, descending=descending, stable=True)
    except TypeError:
        # fallback: add tiny, deterministic noise based on index
        # 注意：仅用于 tie-break（数值非常小），对近似相等但不完全相等的值影响可以忽略
        eps = (torch.arange(x.numel(), device=x.device, dtype=x.dtype) * x.new_tensor(1e-12))
        return torch.argsort(x + eps, descending=descending)


class DGCNNGraphConv(nn.Module):
    """
    论文式(1)：Z = f(D~^{-1} A~ X W)
    其中 A~ = A + I，使用 row-normalized random-walk normalization（左乘 D^{-1}）。
    """

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        # 论文公式没有显式 bias，这里对齐：bias=False
        self.lin = nn.Linear(self.in_dim, self.out_dim, bias=False)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        edge_index: [2, E]，source -> target
        实现：对 target i 聚合所有 source j 的 xw_j，并除以 deg(i)（含自环）
        """
        N = int(x.size(0))
        if N == 0:
            return x.new_zeros((0, self.out_dim))

        # A~ = A + I
        edge_index2, _ = add_self_loops(edge_index, num_nodes=N)
        src, dst = edge_index2[0], edge_index2[1]

        xw = self.lin(x)  # [N, out_dim]

        deg = degree(dst, N, dtype=xw.dtype).clamp_min(1.0)  # [N]
        norm = (1.0 / deg).index_select(0, dst)  # [E]

        msg = xw.index_select(0, src) * norm.unsqueeze(-1)  # [E, out_dim]
        out = xw.new_zeros((N, self.out_dim))
        out.index_add_(0, dst, msg)  # sum over incoming neighbors
        return out


class SortPooling(nn.Module):
    """
    论文 SortPooling：
      - 用最后一层（以及逐层 tie-break）定义节点排序
      - 截断/补零到固定 k
    输出形状：[B, k, d_concat]
    """

    def __init__(self, k: int):
        super().__init__()
        self.k = int(k)
        if self.k <= 0:
            raise ValueError(f"SortPooling requires k>0, got k={k}")

    def _lexicographic_perm(self, zs: List[torch.Tensor]) -> torch.Tensor:
        """
        对单图节点做“从右到左”的字典序排序（descending）：
          - 先比较 Z_h 的最后一个通道，再比较倒数第二个通道，...，
          - 若仍相同，再比较 Z_{h-1} 的最后一个通道，...，直到 Z_1
        zs: [Z1, Z2, ..., Zh]，每个形状 [n, c_t]
        返回 perm（长度 n）
        """
        z_last = zs[-1]
        n = int(z_last.size(0))
        device = z_last.device
        perm = torch.arange(n, device=device)

        # 构造比较键：高优先级在前（Zh_last, ..., Zh_first, Zh-1_last, ..., Z1_first）
        keys_high_to_low: List[torch.Tensor] = []
        for z in reversed(zs):  # Zh, Zh-1, ..., Z1
            ct = int(z.size(1))
            for c in reversed(range(ct)):  # last channel -> first channel
                keys_high_to_low.append(z[:, c])

        # 通过 stable sort 链式实现 lexicographic：从低优先级到高优先级依次稳定排序
        for key in reversed(keys_high_to_low):  # low -> high
            perm = perm[_stable_argsort(key.index_select(0, perm), descending=True)]
        return perm

    def forward(self, z_concat: torch.Tensor, zs: List[torch.Tensor], batch: torch.Tensor) -> torch.Tensor:
        """
        z_concat: [N, d_concat]
        zs: list of per-layer outputs [Z1..Zh], each [N, c_t]
        batch: [N] graph id
        """
        N, d = int(z_concat.size(0)), int(z_concat.size(1))
        if N == 0:
            # no graphs/nodes: return empty
            return z_concat.new_zeros((0, self.k, d))

        B = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        out = z_concat.new_zeros((B, self.k, d))

        for g in range(B):
            idx = (batch == g).nonzero(as_tuple=False).view(-1)
            ng = int(idx.numel())
            if ng == 0:
                continue

            zc_g = z_concat.index_select(0, idx)  # [ng, d]
            zs_g = [z.index_select(0, idx) for z in zs]  # each [ng, c_t]

            perm = self._lexicographic_perm(zs_g)  # [ng]
            z_sorted = zc_g.index_select(0, perm)  # [ng, d]

            if ng >= self.k:
                out[g] = z_sorted[: self.k]
            else:
                out[g, :ng] = z_sorted  # remaining rows already zero-padded
        return out


class DGCNNNet(nn.Module):
    """
    论文 DGCNN（简化但对齐核心结构）：
      1) 多层图卷积提取多尺度节点表示，并拼接 Z1..Zh 得到每个节点 descriptor
      2) SortPooling：排序并统一到 k 个节点 => [B, k, d_concat]
      3) 1D CNN + MLP 做图分类

    论文示例结构常用：
      graph conv: 32,32,32,1
      conv1: out=16, kernel=d_concat, stride=d_concat
      maxpool: k=2,stride=2
      conv2: out=32, kernel=5,stride=1
      dense: 128
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_classes: int,
        num_layers: int = 4,
        k: int = 30,
        dropout: float = 0.5,
        conv1_channels: int = 16,
        conv2_channels: int = 32,
        dense_dim: int = 128,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_classes = int(num_classes)
        self.num_layers = int(num_layers)
        self.k = int(k)
        self.dropout = float(dropout)

        if self.num_layers < 2:
            raise ValueError("DGCNN needs num_layers >= 2 (so that last layer can be 1-d for sorting).")

        # Graph conv dims: [hidden_dim] * (L-1) + [1]  (对齐论文：最后一层用于排序)
        dims = [self.in_dim] + [self.hidden_dim] * (self.num_layers - 1) + [1]
        self.convs = nn.ModuleList(
            [DGCNNGraphConv(dims[i], dims[i + 1]) for i in range(self.num_layers)]
        )

        # 拼接 Z1..Zh
        self.d_concat = self.hidden_dim * (self.num_layers - 1) + 1

        self.sort_pool = SortPooling(k=self.k)

        # 论文的“先展平再 1D conv（kernel=d, stride=d）”
        self.conv1 = nn.Conv1d(
            in_channels=1,
            out_channels=int(conv1_channels),
            kernel_size=self.d_concat,
            stride=self.d_concat,
            padding=0,
            bias=True,
        )
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)

        # 第二个 1D conv（论文 kernel=5, stride=1），这里加 padding=2 保持长度、也避免小 k 时崩溃
        self.conv2 = nn.Conv1d(
            in_channels=int(conv1_channels),
            out_channels=int(conv2_channels),
            kernel_size=5,
            stride=1,
            padding=2,
            bias=True,
        )

        self.classifier = nn.Sequential(
            nn.Linear(int(conv2_channels), int(dense_dim)),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(int(dense_dim), self.num_classes),
        )

    def forward(self, data) -> torch.Tensor:
        x = data.x
        edge_index = data.edge_index
        batch: Optional[torch.Tensor] = getattr(data, "batch", None)

        if batch is None:
            batch = x.new_zeros(x.size(0), dtype=torch.long)

        h = x.to(torch.float)

        zs: List[torch.Tensor] = []
        for li, conv in enumerate(self.convs):
            h = conv(h, edge_index)
            # 论文：graph conv 用 tanh
            h = torch.tanh(h)
            zs.append(h)

        z_concat = torch.cat(zs, dim=-1)  # [N, d_concat]

        # SortPooling => [B, k, d_concat]
        zsp = self.sort_pool(z_concat=z_concat, zs=zs, batch=batch)

        # Flatten row-wise => [B, 1, k*d_concat]
        B = int(zsp.size(0))
        flat = zsp.reshape(B, self.k * self.d_concat).unsqueeze(1)

        # 1D conv over flattened sequence
        y = self.conv1(flat)          # [B, conv1_channels, k]
        y = F.relu(y)

        # maxpool (guard for very small k)
        if y.size(-1) >= 2:
            y = self.pool1(y)         # [B, conv1_channels, floor(k/2)]

        y = self.conv2(y)             # [B, conv2_channels, L]
        y = F.relu(y)

        # global max over length => [B, conv2_channels]
        y = torch.amax(y, dim=-1)

        logits = self.classifier(y)
        return logits