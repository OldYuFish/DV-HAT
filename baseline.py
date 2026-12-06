# baseline.py
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from typing import Dict, Tuple, Optional, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Subset

from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.utils import degree
from ogb.graphproppred import PygGraphPropPredDataset

from baselines.hg_gin import HGGinNet
from baselines.gat import GATNet
from baselines.gcn import GCNNet
from baselines.hypergcn import HyperGCNNet
from baselines.dgcnn import DGCNNNet
from baselines.fine_tuning import GTuningNet, estimate_oracle_graphon

# >>> HEAL
from baselines.heal import HEALNet


_real_load = torch.load


def _load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _real_load(*args, **kwargs)


torch.load = _load


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device_str: str) -> torch.device:
    if device_str == "cpu":
        return torch.device("cpu")
    if device_str.startswith("cuda") and torch.cuda.is_available():
        return torch.device(device_str)
    return torch.device("cpu")


def ensure_dir(path: str) -> None:
    if path and (not os.path.exists(path)):
        os.makedirs(path, exist_ok=True)


def is_ogbg(name: str) -> bool:
    n = name.lower()
    return n.startswith("ogbg-") or n.startswith("ogbg_")


def norm_ogbg_name(name: str) -> str:
    # 兼容你现在默认写的 ogbg_molbbbp
    return name.replace("_", "-")


def apply_x_mode(data, x_mode: str):
    """
    x_mode:
      - dataset: 有 x 用 x；无 x => ones
      - ones: 强制全 1 特征
      - degree: 度数标量 (N,1)
      - degree+ones: 拼接 [degree, ones] (N,2)
      - degree+dataset: 有 x 则拼接 [x, degree]；无 x 则 degree
    """
    n = data.num_nodes
    deg = degree(data.edge_index[0], n).view(-1, 1).to(torch.float)

    if x_mode == "ones":
        data.x = torch.ones((n, 1), dtype=torch.float)
    elif x_mode == "degree":
        data.x = deg
    elif x_mode == "degree+ones":
        ones = torch.ones((n, 1), dtype=torch.float)
        data.x = torch.cat([deg, ones], dim=-1)
    elif x_mode == "degree+dataset":
        if data.x is None:
            data.x = deg
        else:
            data.x = torch.cat([data.x.to(torch.float), deg], dim=-1)
    elif x_mode == "dataset":
        if data.x is None:
            data.x = torch.ones((n, 1), dtype=torch.float)
        else:
            data.x = data.x.to(torch.float)
    else:
        raise ValueError(f"未知 x_mode: {x_mode}")

    if data.y is not None:
        data.y = data.y.view(-1).to(torch.long)
    return data


def load_dataset(root: str, name: str, use_node_attr: bool, x_mode: str):
    if is_ogbg(name):
        ogb_name = norm_ogbg_name(name)
        dataset = PygGraphPropPredDataset(name=ogb_name, root=root)
    else:
        dataset = TUDataset(root=root, name=name, use_node_attr=use_node_attr)

    # 确保缓存存在（不同 PyG 版本里 _data_list 可能初始为 None）
    if getattr(dataset, "_data_list", None) is None:
        dataset._data_list = [None] * len(dataset)

    # 预处理并写入缓存：避免每次getitem重复算 degree / ones 等
    for i in range(len(dataset)):
        d = dataset.get(i)
        d = apply_x_mode(d, x_mode)
        dataset._data_list[i] = d

    return dataset


def dataset_labels_numpy(dataset) -> np.ndarray:
    ys = []
    for i in range(len(dataset)):
        y = dataset.get(i).y
        if y is None:
            ys.append(-1)
            continue
        y = y.view(-1)
        if y.numel() != 1:
            raise ValueError(
                f"Only single-task graph classification is supported here, but got y with numel={y.numel()} "
                f"(multi-task OGBG needs BCE/masking + metric changes)."
            )
        ys.append(int(y.item()))
    return np.asarray(ys, dtype=np.int64)


def stratified_train_val_split(
    trainval_idx: np.ndarray,
    labels: np.ndarray,
    val_ratio: float,
    seed: int,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    if val_ratio <= 0:
        return trainval_idx, None

    from sklearn.model_selection import StratifiedShuffleSplit

    y = labels[trainval_idx]
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    tr_sub, va_sub = next(splitter.split(np.zeros(len(trainval_idx)), y))
    train_idx = trainval_idx[tr_sub]
    val_idx = trainval_idx[va_sub]
    return train_idx, val_idx


def stratified_label_unlabel_split(
    train_idx: np.ndarray,
    labels: np.ndarray,
    label_rate: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    HEAL 用：在 train_idx 内分层划分 labeled/unlabeled：
      - 每类至少 1 个 labeled（若该类在 train_idx 中样本数>=1）
      - label_rate=1 => unlabeled 为空
    """
    if label_rate <= 0:
        raise ValueError(f"label_rate must be > 0, got {label_rate}")

    rng = np.random.RandomState(int(seed))
    classes = np.unique(labels[train_idx])

    labeled_list = []
    unlabeled_list = []

    for c in classes:
        idx_c = train_idx[labels[train_idx] == c].copy()
        rng.shuffle(idx_c)
        n = int(idx_c.size)
        if n <= 0:
            continue

        if label_rate >= 1.0 or n == 1:
            n_lab = n
        else:
            n_lab = int(np.floor(n * float(label_rate)))
            n_lab = max(1, n_lab)  # 至少 1
            n_lab = min(n_lab, n)  # 至多 n

        labeled_list.append(idx_c[:n_lab])
        unlabeled_list.append(idx_c[n_lab:])

    labeled_idx = np.concatenate(labeled_list) if labeled_list else np.array([], dtype=np.int64)
    unlabeled_idx = np.concatenate(unlabeled_list) if unlabeled_list else np.array([], dtype=np.int64)

    rng.shuffle(labeled_idx)
    rng.shuffle(unlabeled_idx)
    return labeled_idx.astype(np.int64), unlabeled_idx.astype(np.int64)


def sample_graphs_for_oracle(dataset, idx: np.ndarray, max_graphs: int, seed: int) -> List:
    """
    从训练 index 中采样一部分图用于估计 oracle graphon / bases 初始化。
    """
    if max_graphs <= 0 or max_graphs >= len(idx):
        chosen = idx
    else:
        rng = np.random.RandomState(seed)
        chosen = rng.choice(idx, size=max_graphs, replace=False)

    graphs = [dataset.get(int(i)) for i in chosen.tolist()]
    return graphs


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Dict[str, float]:
    model.train()
    total_loss, total_correct, total_graphs = 0.0, 0, 0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)

        logits = model(batch)
        y = batch.y.view(-1)
        loss = F.cross_entropy(logits, y)

        loss.backward()
        optimizer.step()

        bs = int(y.size(0))
        total_loss += float(loss.item()) * bs
        total_correct += int((logits.argmax(-1) == y).sum().item())
        total_graphs += bs

    return {"loss": total_loss / max(1, total_graphs), "acc": total_correct / max(1, total_graphs)}


def train_one_epoch_gtuning(
    model: GTuningNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    gt_lambda: float,
) -> Dict[str, float]:
    """
    G-TUNING: L = CE + λ * L_GW
    """
    model.train()
    total_loss, total_correct, total_graphs = 0.0, 0, 0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)

        logits, aux = model.forward_with_aux(batch)
        y = batch.y.view(-1)

        loss_task = F.cross_entropy(logits, y)
        loss = loss_task + float(gt_lambda) * aux

        loss.backward()
        optimizer.step()

        bs = int(y.size(0))
        total_loss += float(loss.item()) * bs
        total_correct += int((logits.argmax(-1) == y).sum().item())
        total_graphs += bs

    return {"loss": total_loss / max(1, total_graphs), "acc": total_correct / max(1, total_graphs)}


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    total_loss, total_correct, total_graphs = 0.0, 0, 0

    for batch in loader:
        batch = batch.to(device)
        logits = model(batch)
        y = batch.y.view(-1)
        loss = F.cross_entropy(logits, y)

        bs = int(y.size(0))
        total_loss += float(loss.item()) * bs
        total_correct += int((logits.argmax(-1) == y).sum().item())
        total_graphs += bs

    return {"loss": total_loss / max(1, total_graphs), "acc": total_correct / max(1, total_graphs)}


# =========================
# HEAL training utils (Eq.8-12, Algorithm 1)
# =========================
class HEALMemoryBank:
    """
    FIFO memory bank（论文：queue 存 anchor graphs 的两分支表征）
    存储：
      - s_bank: hypergraph branch graph embeddings
      - t_bank: line-graph  branch graph embeddings
    """

    def __init__(self, size: int, dim: int, device: torch.device):
        self.size = int(size)
        self.dim = int(dim)
        self.device = device

        if self.size <= 0:
            raise ValueError(f"memory bank size must be > 0, got {self.size}")

        self.s_bank = torch.zeros((self.size, self.dim), device=self.device)
        self.t_bank = torch.zeros((self.size, self.dim), device=self.device)
        self.ptr = 0
        self.full = False

    def __len__(self) -> int:
        return self.size if self.full else self.ptr

    @torch.no_grad()
    def enqueue(self, s: torch.Tensor, t: torch.Tensor) -> None:
        """
        s,t: [B,dim]
        """
        if s is None or t is None:
            return
        if s.numel() == 0:
            return

        s = s.detach().to(self.device)
        t = t.detach().to(self.device)

        bs = int(s.size(0))
        if bs >= self.size:
            self.s_bank.copy_(s[-self.size :])
            self.t_bank.copy_(t[-self.size :])
            self.ptr = 0
            self.full = True
            return

        end = self.ptr + bs
        if end <= self.size:
            self.s_bank[self.ptr : end] = s
            self.t_bank[self.ptr : end] = t
            self.ptr = end
            if self.ptr == self.size:
                self.ptr = 0
                self.full = True
        else:
            first = self.size - self.ptr
            self.s_bank[self.ptr :] = s[:first]
            self.t_bank[self.ptr :] = t[:first]
            rest = bs - first
            self.s_bank[:rest] = s[first:]
            self.t_bank[:rest] = t[first:]
            self.ptr = rest
            self.full = True

    def get(self) -> Tuple[torch.Tensor, torch.Tensor]:
        n = len(self)
        return self.s_bank[:n], self.t_bank[:n]


def heal_relational_consistency_loss(
    s_u: torch.Tensor,  # [Bu,d]
    t_u: torch.Tensor,  # [Bu,d]
    bank: HEALMemoryBank,
    tau: float = 0.5,
) -> torch.Tensor:
    """
    论文 Eq.(8)-(10)：
      P_u = softmax( cos(s_u, s_m) / tau )
      Q_u = softmax( cos(t_u, t_m) / tau )
      Lcon = 1/2 [ KL(P||Q) + KL(Q||P) ]
    """
    device = s_u.device
    if s_u.numel() == 0 or t_u.numel() == 0 or len(bank) == 0:
        return torch.zeros((), device=device)

    sb, tb = bank.get()  # [M,d]
    if sb.numel() == 0:
        return torch.zeros((), device=device)

    su = F.normalize(s_u, dim=-1, eps=1e-12)
    tu = F.normalize(t_u, dim=-1, eps=1e-12)
    sb = F.normalize(sb, dim=-1, eps=1e-12)
    tb = F.normalize(tb, dim=-1, eps=1e-12)

    # cosine sims -> distribution over anchors
    logits_p = (su @ sb.t()) / max(1e-12, float(tau))  # [Bu,M]
    logits_q = (tu @ tb.t()) / max(1e-12, float(tau))  # [Bu,M]

    logP = F.log_softmax(logits_p, dim=-1)
    logQ = F.log_softmax(logits_q, dim=-1)
    P = logP.exp()
    Q = logQ.exp()

    kl_pq = (P * (logP - logQ)).sum(dim=-1)  # [Bu]
    kl_qp = (Q * (logQ - logP)).sum(dim=-1)  # [Bu]
    return 0.5 * (kl_pq + kl_qp).mean()


@torch.no_grad()
def heal_prefill_memory_bank(
    model: HEALNet,
    labeled_loader: DataLoader,
    device: torch.device,
    bank: HEALMemoryBank,
) -> None:
    """
    严格对应 Algorithm 1 Step 2：
      Select M anchor graphs from labeled set to construct the memory bank.

    做法：用 labeled_loader（shuffle=True）跑若干 batch，把 (s,t) 入队直到填满或数据用完。
    """
    if len(bank) > 0:
        return

    was_training = model.training
    model.eval()

    for batch in labeled_loader:
        batch = batch.to(device)
        _, s, t = model(batch, return_embeddings=True)
        bank.enqueue(s, t)
        if len(bank) >= bank.size:
            break

    if was_training:
        model.train()


def train_one_epoch_heal(
    model: HEALNet,
    labeled_loader: DataLoader,
    unlabeled_loader: Optional[DataLoader],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    bank: HEALMemoryBank,
    beta: float = 0.01,
    tau: float = 0.5,
) -> Dict[str, float]:
    """
    HEAL 一轮训练（严格按论文 Algorithm 1 / Eq.12 的顺序）：
      1) sample B_L, B_U
      2) forward
      3) compute Lcon (using current bank)
      4) compute Lsup
      5) update params by GD to minimize L = Lsup + beta*Lcon
      6) update memory bank FIFO  (Step 9)

    注意：bank.enqueue 放在 optimizer.step() 之后，确保本次迭代的 con_loss 不“偷看”当前 labeled batch。
    """
    model.train()
    total_loss = 0.0
    total_sup = 0.0
    total_con = 0.0
    total_correct = 0
    total_graphs = 0

    it_u = iter(unlabeled_loader) if (unlabeled_loader is not None) else None

    for batch_l in labeled_loader:
        batch_l = batch_l.to(device)
        y = batch_l.y.view(-1)

        batch_u = None
        if it_u is not None:
            try:
                batch_u = next(it_u)
            except StopIteration:
                it_u = iter(unlabeled_loader)
                batch_u = next(it_u)
            batch_u = batch_u.to(device)

        optimizer.zero_grad(set_to_none=True)

        # labeled forward
        logits_l, s_l, t_l = model(batch_l, return_embeddings=True)
        sup_loss = F.cross_entropy(logits_l, y)

        # unlabeled forward + consistency (Eq.8-10)
        con_loss = torch.zeros((), device=device)
        if batch_u is not None and float(beta) > 0 and len(bank) > 0:
            _, s_u, t_u = model(batch_u, return_embeddings=True)
            con_loss = heal_relational_consistency_loss(s_u, t_u, bank, tau=tau)

        loss = sup_loss + float(beta) * con_loss
        loss.backward()
        optimizer.step()

        # FIFO 更新 memory bank（Algorithm 1 Step 9）
        bank.enqueue(s_l, t_l)

        bs = int(y.size(0))
        total_graphs += bs
        total_loss += float(loss.detach().item()) * bs
        total_sup += float(sup_loss.detach().item()) * bs
        total_con += float(con_loss.detach().item()) * bs
        total_correct += int((logits_l.argmax(-1) == y).sum().item())

    return {
        "loss": total_loss / max(1, total_graphs),
        "acc": total_correct / max(1, total_graphs),
        "sup_loss": total_sup / max(1, total_graphs),
        "con_loss": total_con / max(1, total_graphs),
        "bank_size": float(len(bank)),
    }


# =========================
# Args / CLI
# =========================
@dataclass
class Args:
    dataset: str = "MUTAG"
    root: str = "./data"

    baselines: str = "hg_gin"  # hg_gin | gat | gcn | hypergcn | dgcnn | g_tuning | heal

    use_node_attr: bool = False
    x_mode: str = "dataset"

    hidden_dim: int = 64
    num_layers: int = 4
    heads: int = 4

    # hg_gin only
    k: int = 2
    knn_dynamic: bool = True
    mlp_ratio: float = 2.0

    dropout: float = 0.5
    attn_dropout: float = 0.1

    readout: str = "sum"
    jk: str = "concat"

    batch_size: int = 64
    epochs: int = 200
    patience: int = 50
    lr: float = 1e-3
    weight_decay: float = 5e-4

    folds: int = 10
    runs: int = 1
    val_ratio: float = 0.2

    num_workers: int = 0
    device: str = "cuda"
    seed: int = 42

    out_csv: str = ""
    verbose: int = 1

    # dgcnn only
    sp_k: int = 30

    # -------------------------
    # G-TUNING only
    # -------------------------
    gt_lambda: float = 0.1

    gt_num_bases: int = 32  # C
    gt_basis_size: int = 30  # M
    gt_oracle_size: int = 50  # D

    gt_coeff_gnn_layers: int = 2
    gt_gw_epsilon: float = 5e-2
    gt_gw_iters: int = 8
    gt_sinkhorn_iters: int = 50
    gt_detach_transport: bool = True

    gt_oracle_method: str = "avg"  # avg / sgb
    gt_oracle_max_graphs: int = 200  # 估计 oracle 使用的图数量（从训练集采样）
    gt_oracle_outer_iters: int = 10  # sgb 外层迭代

    # -------------------------
    # HEAL only
    # -------------------------
    label_rate: float = 0.1  # train 内 labeled 占比（其余当 unlabeled）
    heal_hyperedges: int = 32  # k (论文默认 32)
    heal_beta: float = 0.01  # β (Eq.12)
    heal_tau: float = 0.5  # τ (Eq.8-9; 论文默认 0.5)
    heal_memory_size: int = 256  # M anchors
    heal_gnn_layers: int = 3  # GIN 层数（节点编码器）
    heal_line_layers: int = 1  # 线图 GCN 层数


def parse_args() -> Args:
    p = argparse.ArgumentParser(
        description="Baselines runner (hg_gin / gat / gcn / hypergcn / dgcnn / g_tuning / heal) (PyG, no test set)"
    )

    p.add_argument("--dataset", type=str, default="ogbg_molbace")
    p.add_argument("--root", type=str, default="./data/OGB")

    p.add_argument(
        "--baselines",
        type=str,
        default="hypergcn",
        choices=["hg_gin", "gat", "gcn", "hypergcn", "dgcnn", "g_tuning", "heal"],
        help="选择运行哪个模型：hg_gin / gat / gcn / hypergcn / dgcnn / g_tuning / heal",
    )

    p.add_argument("--use_node_attr", action="store_true")
    p.add_argument(
        "--x_mode",
        type=str,
        default="dataset",
        choices=["dataset", "ones", "degree", "degree+ones", "degree+dataset"],
    )

    p.add_argument("--hidden_dim", type=int, default=64)
    p.add_argument("--num_layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)

    # hg_gin only
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--mlp_ratio", type=float, default=2.0)

    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--attn_dropout", type=float, default=0.1)

    p.add_argument("--readout", type=str, default="sum", choices=["sum", "mean"])
    p.add_argument("--jk", type=str, default="concat", choices=["concat", "last"])

    # hg_gin only
    g = p.add_mutually_exclusive_group()
    g.add_argument("--knn_dynamic", dest="knn_dynamic", action="store_true", help="hg_gin: 每层重算 cosine-kNN (默认)")
    g.add_argument("--knn_static", dest="knn_dynamic", action="store_false", help="hg_gin: 只用初始表示构造一次 kNN")
    p.set_defaults(knn_dynamic=True)

    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--patience", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=5e-4)

    p.add_argument("--folds", type=int, default=10)
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--val_ratio", type=float, default=0.2)

    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--out_csv", type=str, default="")
    p.add_argument("--verbose", type=int, default=1, choices=[0, 1])

    # dgcnn only
    p.add_argument("--sp_k", type=int, default=30, help="dgcnn: SortPooling 的 k（固定输出节点数）")

    # -------------------------
    # G-TUNING args
    # -------------------------
    p.add_argument("--gt_lambda", type=float, default=0.1, help="G-TUNING: λ（辅助 loss 权重）")
    p.add_argument("--gt_num_bases", type=int, default=32, help="G-TUNING: bases 数 C")
    p.add_argument("--gt_basis_size", type=int, default=30, help="G-TUNING: 预测 graphon 大小 M")
    p.add_argument("--gt_oracle_size", type=int, default=50, help="G-TUNING: oracle graphon 大小 D")
    p.add_argument("--gt_coeff_gnn_layers", type=int, default=2, help="G-TUNING: Ψ 的 GNN 层数")

    p.add_argument("--gt_gw_epsilon", type=float, default=5e-2, help="G-TUNING: entropic GW 的 epsilon")
    p.add_argument("--gt_gw_iters", type=int, default=8, help="G-TUNING: GW 外层迭代次数")
    p.add_argument("--gt_sinkhorn_iters", type=int, default=50, help="G-TUNING: Sinkhorn 迭代次数")

    g2 = p.add_mutually_exclusive_group()
    g2.add_argument("--gt_detach_transport", dest="gt_detach_transport", action="store_true", help="训练时固定 T（默认）")
    g2.add_argument("--gt_backprop_transport", dest="gt_detach_transport", action="store_false", help="对 T 也反传（慢）")
    p.set_defaults(gt_detach_transport=True)

    p.add_argument("--gt_oracle_method", type=str, default="sgb", choices=["avg", "sgb"], help="oracle graphon 估计方法")
    p.add_argument("--gt_oracle_max_graphs", type=int, default=100, help="估计 oracle 用的训练图采样数量")
    p.add_argument("--gt_oracle_outer_iters", type=int, default=10, help="sgb: barycenter 外层迭代")

    # -------------------------
    # HEAL args
    # -------------------------
    p.add_argument("--label_rate", type=float, default=0.1, help="HEAL: train 内 labeled 的比例，其余当 unlabeled")
    p.add_argument("--heal_hyperedges", type=int, default=32, help="HEAL: hyperedge 数 k")
    p.add_argument("--heal_beta", type=float, default=0.01, help="HEAL: consistency loss 权重 β")
    p.add_argument("--heal_tau", type=float, default=0.5, help="HEAL: temperature")
    p.add_argument("--heal_memory_size", type=int, default=256, help="HEAL: memory bank 大小 M（anchor graphs 数）")
    p.add_argument("--heal_gnn_layers", type=int, default=3, help="HEAL: GIN 结点编码器层数")
    p.add_argument("--heal_line_layers", type=int, default=1, help="HEAL: 线图 GCN 层数")

    ns = p.parse_args()
    return Args(**vars(ns))


def maybe_write_csv_header(path: str) -> None:
    if not path:
        return
    ensure_dir(os.path.dirname(path))
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["time", "dataset", "run", "fold", "best_epoch", "best_val_acc", "args_json"],
        )
        w.writeheader()


def append_csv(path: str, row: Dict) -> None:
    if not path:
        return
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["time", "dataset", "run", "fold", "best_epoch", "best_val_acc", "args_json"],
        )
        w.writerow(row)


def main() -> None:
    args = parse_args()
    device = get_device(args.device)

    set_seed(args.seed)
    dataset = load_dataset(args.root, args.dataset, args.use_node_attr, args.x_mode)
    labels = dataset_labels_numpy(dataset)

    sample = dataset[0]
    in_dim = int(sample.x.size(-1))
    if hasattr(dataset, "num_classes"):
        num_classes = int(dataset.num_classes)
    else:
        # OGBG: 从标签推断类别数（单任务分类）
        labeled = labels[labels >= 0]
        if labeled.size == 0:
            raise ValueError("No labeled graphs found (all labels are -1).")
        num_classes = int(labeled.max() + 1)

    if args.verbose:
        print("==== Baselines runner (no test set) ====")
        print(f"Model: {args.baselines}")
        print(f"Dataset: {args.dataset} | graphs={len(dataset)} | classes={num_classes} | in_dim={in_dim}")
        print(f"x_mode={args.x_mode} | use_node_attr={args.use_node_attr}")
        print(f"hidden_dim={args.hidden_dim} layers={args.num_layers} heads={args.heads}")
        if args.baselines == "hg_gin":
            print(f"[hg_gin] k={args.k} knn_dynamic={args.knn_dynamic} mlp_ratio={args.mlp_ratio}")
        if args.baselines == "hypergcn":
            print("[hypergcn] hyperedges=ego(from edge_index) | expansion=mediators (paper HyperGCN)")
        if args.baselines == "dgcnn":
            print(f"[dgcnn] sp_k={args.sp_k}")
        if args.baselines == "g_tuning":
            print(
                f"[g_tuning] lambda={args.gt_lambda} C={args.gt_num_bases} M={args.gt_basis_size} D={args.gt_oracle_size} "
                f"oracle_method={args.gt_oracle_method} oracle_max_graphs={args.gt_oracle_max_graphs}"
            )
            print(
                f"[g_tuning] gw_eps={args.gt_gw_epsilon} gw_iters={args.gt_gw_iters} "
                f"sinkhorn_iters={args.gt_sinkhorn_iters} detach_transport={args.gt_detach_transport}"
            )
        if args.baselines == "heal":
            print(
                f"[heal] label_rate={args.label_rate} k_hyperedges={args.heal_hyperedges} "
                f"beta={args.heal_beta} tau={args.heal_tau} M={args.heal_memory_size} "
                f"gnn_layers={args.heal_gnn_layers} line_layers={args.heal_line_layers}"
            )
        print(f"readout={args.readout} jk={args.jk}")
        print(f"device={device} seed={args.seed}")
        print(f"Split: train/val = {1.0 - args.val_ratio:.0%}/{args.val_ratio:.0%} (no test set)")
        print("========================================\n")

    maybe_write_csv_header(args.out_csv)

    t0 = time.time()
    all_idx = np.where(labels >= 0)[0].astype(np.int64)

    for run in range(args.runs):
        run_seed = args.seed + run
        set_seed(run_seed)

        fold_accs: List[float] = []

        if args.verbose:
            print(f"===== Run {run+1}/{args.runs} (seed={run_seed}) =====")

        for fold in range(1, args.folds + 1):
            split_seed = run_seed * 1000 + fold

            train_idx, val_idx = stratified_train_val_split(
                trainval_idx=all_idx,
                labels=labels,
                val_ratio=args.val_ratio,
                seed=split_seed,
            )
            assert val_idx is not None and len(val_idx) > 0

            # -------------------------
            # DataLoaders
            # -------------------------
            if args.baselines == "heal":
                # train 内再分 labeled/unlabeled（分层）
                lab_idx, unlab_idx = stratified_label_unlabel_split(
                    train_idx=train_idx,
                    labels=labels,
                    label_rate=float(args.label_rate),
                    seed=split_seed + 17,
                )

                labeled_loader = DataLoader(
                    Subset(dataset, lab_idx.tolist()),
                    batch_size=args.batch_size,
                    shuffle=True,
                    num_workers=args.num_workers,
                )
                unlabeled_loader = None
                if int(unlab_idx.size) > 0:
                    unlabeled_loader = DataLoader(
                        Subset(dataset, unlab_idx.tolist()),
                        batch_size=args.batch_size,
                        shuffle=True,
                        num_workers=args.num_workers,
                    )

                val_loader = DataLoader(
                    Subset(dataset, val_idx.tolist()),
                    batch_size=args.batch_size,
                    shuffle=False,
                    num_workers=args.num_workers,
                )

            else:
                train_loader = DataLoader(
                    Subset(dataset, train_idx.tolist()),
                    batch_size=args.batch_size,
                    shuffle=True,
                    num_workers=args.num_workers,
                )
                val_loader = DataLoader(
                    Subset(dataset, val_idx.tolist()),
                    batch_size=args.batch_size,
                    shuffle=False,
                    num_workers=args.num_workers,
                )

            set_seed(split_seed)

            # -------------------------
            # Build model
            # -------------------------
            if args.baselines == "hg_gin":
                model: torch.nn.Module = HGGinNet(
                    in_dim=in_dim,
                    hidden_dim=args.hidden_dim,
                    num_classes=num_classes,
                    num_layers=args.num_layers,
                    heads=args.heads,
                    k=args.k,
                    dropout=args.dropout,
                    attn_dropout=args.attn_dropout,
                    mlp_ratio=args.mlp_ratio,
                    readout=args.readout,
                    jk=args.jk,
                    knn_dynamic=args.knn_dynamic,
                ).to(device)

            elif args.baselines == "gat":
                model = GATNet(
                    in_dim=in_dim,
                    hidden_dim=args.hidden_dim,
                    num_classes=num_classes,
                    num_layers=args.num_layers,
                    heads=args.heads,
                    dropout=args.dropout,
                    attn_dropout=args.attn_dropout,
                    readout=args.readout,
                    jk=args.jk,
                ).to(device)

            elif args.baselines == "gcn":
                model = GCNNet(
                    in_dim=in_dim,
                    hidden_dim=args.hidden_dim,
                    num_classes=num_classes,
                    num_layers=args.num_layers,
                    dropout=args.dropout,
                    readout=args.readout,
                    jk=args.jk,
                ).to(device)

            elif args.baselines == "hypergcn":
                model = HyperGCNNet(
                    in_dim=in_dim,
                    hidden_dim=args.hidden_dim,
                    num_classes=num_classes,
                    num_layers=args.num_layers,
                    dropout=args.dropout,
                    readout=args.readout,
                    jk=args.jk,
                    mode="mediators",
                ).to(device)

            elif args.baselines == "dgcnn":
                model = DGCNNNet(
                    in_dim=in_dim,
                    hidden_dim=args.hidden_dim,  # 建议用 32 更贴近论文
                    num_classes=num_classes,
                    num_layers=args.num_layers,  # 论文常用 4
                    k=args.sp_k,  # SortPooling k
                    dropout=args.dropout,
                ).to(device)

            elif args.baselines == "g_tuning":
                oracle_graphs = sample_graphs_for_oracle(
                    dataset=dataset,
                    idx=train_idx,
                    max_graphs=args.gt_oracle_max_graphs,
                    seed=split_seed,
                )
                W_oracle = estimate_oracle_graphon(
                    graphs=oracle_graphs,
                    size=args.gt_oracle_size,
                    method=args.gt_oracle_method,  # avg / sgb
                    device=device,
                    outer_iters=args.gt_oracle_outer_iters,
                    gw_epsilon=args.gt_gw_epsilon,
                    gw_iters=args.gt_gw_iters,
                    sinkhorn_iters=args.gt_sinkhorn_iters,
                )
                model = GTuningNet(
                    in_dim=in_dim,
                    hidden_dim=args.hidden_dim,
                    num_classes=num_classes,
                    num_layers=args.num_layers,
                    dropout=args.dropout,
                    readout=args.readout,
                    jk=args.jk,
                    gt_num_bases=args.gt_num_bases,
                    gt_basis_size=args.gt_basis_size,
                    gt_oracle_size=args.gt_oracle_size,
                    gt_coeff_gnn_layers=args.gt_coeff_gnn_layers,
                    gt_mlp_ratio=args.mlp_ratio,
                    gw_epsilon=args.gt_gw_epsilon,
                    gw_iters=args.gt_gw_iters,
                    sinkhorn_iters=args.gt_sinkhorn_iters,
                    detach_transport=args.gt_detach_transport,
                ).to(device)

                model.set_oracle_graphon(W_oracle)
                model.init_bases_from_graphs(oracle_graphs, seed=split_seed)

            elif args.baselines == "heal":
                model = HEALNet(
                    in_dim=in_dim,
                    hidden_dim=args.hidden_dim,
                    num_classes=num_classes,
                    gnn_layers=int(args.heal_gnn_layers),
                    num_hyperedges=int(args.heal_hyperedges),
                    line_layers=int(args.heal_line_layers),
                    dropout=args.dropout,
                ).to(device)

            else:
                raise ValueError(f"Unknown model: {args.baselines}")

            opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

            # HEAL: memory bank
            bank = None
            if args.baselines == "heal":
                bank = HEALMemoryBank(size=args.heal_memory_size, dim=args.hidden_dim, device=device)
                # Algorithm 1 Step 2: 预填充 bank（anchors 来自 labeled set）
                heal_prefill_memory_bank(
                    model=model,  # type: ignore[arg-type]
                    labeled_loader=labeled_loader,  # type: ignore[name-defined]
                    device=device,
                    bank=bank,
                )

            best_val_acc = -1.0
            best_epoch = -1
            best_state = None
            bad_count = 0

            for epoch in range(1, args.epochs + 1):
                if args.baselines == "g_tuning":
                    _ = train_one_epoch_gtuning(
                        model=model,  # type: ignore[arg-type]
                        loader=train_loader,  # type: ignore[name-defined]
                        optimizer=opt,
                        device=device,
                        gt_lambda=args.gt_lambda,
                    )
                elif args.baselines == "heal":
                    assert bank is not None
                    _ = train_one_epoch_heal(
                        model=model,  # type: ignore[arg-type]
                        labeled_loader=labeled_loader,  # type: ignore[name-defined]
                        unlabeled_loader=unlabeled_loader,  # type: ignore[name-defined]
                        optimizer=opt,
                        device=device,
                        bank=bank,
                        beta=float(args.heal_beta),
                        tau=float(args.heal_tau),
                    )
                else:
                    _ = train_one_epoch(model, train_loader, opt, device)  # type: ignore[name-defined]

                va = evaluate(model, val_loader, device)
                val_acc = va["acc"]

                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_epoch = epoch
                    best_state = copy.deepcopy(model.state_dict())
                    bad_count = 0
                else:
                    bad_count += 1

                if args.patience > 0 and bad_count >= args.patience:
                    break

            if best_state is not None:
                model.load_state_dict(best_state)

            fold_accs.append(best_val_acc)

            if args.verbose:
                print(
                    f"[{args.baselines} | Run {run+1} Fold {fold:02d}] best_epoch={best_epoch:03d} "
                    f"best_val_acc={best_val_acc:.4f}"
                )

            append_csv(
                args.out_csv,
                {
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "dataset": args.dataset,
                    "run": run + 1,
                    "fold": fold,
                    "best_epoch": best_epoch,
                    "best_val_acc": best_val_acc,
                    "args_json": json.dumps(asdict(args), ensure_ascii=False),
                },
            )

        run_mean = float(np.mean(fold_accs))
        run_std = float(np.std(fold_accs))

        print("==== Final ====")
        print(f"Model: {args.baselines}")
        print(f"Dataset: {args.dataset}")
        print(f"Runs: {args.runs}, Folds: {args.folds}, val_ratio: {args.val_ratio}")
        if args.baselines == "heal":
            print(f"HEAL label_rate={args.label_rate} beta={args.heal_beta} tau={args.heal_tau} M={args.heal_memory_size}")
        print(f"Mean over folds (val acc): {run_mean:.4f} ± {run_std:.4f}")
        print(f"Total time: {time.time() - t0:.1f}s")
        print("===============")


if __name__ == "__main__":
    main()
