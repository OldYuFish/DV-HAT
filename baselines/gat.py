# gat.py
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_add_pool, global_mean_pool


class GATNet(nn.Module):
    """
    标准 GAT 图分类 baseline（PyG GATConv）：
      - node_encoder: Linear(in_dim -> hidden_dim)
      - num_layers 层 GATConv（多头 concat，保证输出维度=hidden_dim）
      - READOUT (sum/mean)；可选 jk=concat：拼接 l=0..L 的 READOUT
      - MLP classifier
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_classes: int,
        num_layers: int = 4,
        heads: int = 4,
        dropout: float = 0.5,
        attn_dropout: float = 0.1,
        readout: str = "sum",   # sum/mean
        jk: str = "concat",     # concat/last
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.heads = int(heads)
        self.dropout = float(dropout)
        self.attn_dropout = float(attn_dropout)
        self.readout = str(readout)
        self.jk = str(jk)

        if self.hidden_dim % self.heads != 0:
            raise ValueError(f"[GAT] hidden_dim={hidden_dim} must be divisible by heads={heads}")

        self.node_encoder = nn.Linear(int(in_dim), self.hidden_dim)

        out_per_head = self.hidden_dim // self.heads
        self.convs = nn.ModuleList(
            [
                GATConv(
                    in_channels=self.hidden_dim,
                    out_channels=out_per_head,
                    heads=self.heads,
                    concat=True,              # out_dim = out_channels * heads = hidden_dim
                    dropout=self.attn_dropout,
                    add_self_loops=True,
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

    def forward(self, data) -> torch.Tensor:
        x = data.x
        edge_index = data.edge_index
        batch = getattr(data, "batch", None)

        if batch is None:
            batch = x.new_zeros(x.size(0), dtype=torch.long)

        h = self.node_encoder(x.to(torch.float))
        h = F.dropout(h, p=self.dropout, training=self.training)

        readouts = [self._pool(h, batch)]  # l=0

        for conv in self.convs:
            h = conv(h, edge_index)
            h = F.elu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            readouts.append(self._pool(h, batch))

        if self.jk == "concat":
            g = torch.cat(readouts, dim=-1)
        else:
            g = readouts[-1]

        logits = self.classifier(g)
        return logits