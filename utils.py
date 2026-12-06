from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Generator, Optional

import numpy as np
import torch
import torch_geometric.transforms as T
from torch_geometric.data import Data
from torch_geometric.datasets import TUDataset


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    pred = logits.argmax(dim=-1)
    return float((pred == y).float().mean().item())


@dataclass
class Split:
    train_idx: np.ndarray
    val_idx: np.ndarray


def make_splits(
    labels: np.ndarray,
    folds: int = 10,
    seed: int = 42,
    val_ratio: float = 0.2,
) -> Generator[Split, None, None]:
    """
    重复的分层（按类别）Hold-out 划分：
      - 每个 fold 都把数据按 val_ratio 划成 train/val（默认 80/20）
      - 不再生成/使用 test 集
    注意：这里的 folds 表示“重复次数”，不是传统 K-fold（互斥划分）。
    """
    labels = np.asarray(labels).astype(int)
    classes = np.unique(labels)

    for f in range(int(folds)):
        rng_f = np.random.default_rng(int(seed) + 1000 + f)

        train_idx_list = []
        val_idx_list = []

        for c in classes:
            idx_c = np.where(labels == c)[0].astype(int)
            idx_c = idx_c.copy()
            rng_f.shuffle(idx_c)

            n = int(idx_c.size)
            if val_ratio <= 0 or n <= 1:
                n_val = 0
            else:
                n_val = int(np.floor(n * float(val_ratio)))
                # 至少给 val 留 1 个样本（若该类样本数>=2）
                n_val = max(1, n_val)
                # 同时保证 train 里也至少有 1 个样本
                n_val = min(n_val, n - 1)

            val_idx_list.append(idx_c[:n_val])
            train_idx_list.append(idx_c[n_val:])

        val_idx = np.concatenate(val_idx_list) if len(val_idx_list) else np.array([], dtype=int)
        train_idx = np.concatenate(train_idx_list) if len(train_idx_list) else np.array([], dtype=int)

        rng_f.shuffle(train_idx)
        rng_f.shuffle(val_idx)

        yield Split(train_idx=train_idx, val_idx=val_idx)


def make_random_splits(
    num_samples: int,
    folds: int = 10,
    seed: int = 42,
    val_ratio: float = 0.2,
) -> Generator[Split, None, None]:
    """
    多标签/多任务时无法做“分层分类标签”的 stratified split，
    这里提供重复随机 Hold-out 划分（folds=重复次数）。
    """
    n = int(num_samples)
    if n <= 0:
        for _ in range(int(folds)):
            yield Split(train_idx=np.array([], dtype=int), val_idx=np.array([], dtype=int))
        return

    for f in range(int(folds)):
        rng = np.random.default_rng(int(seed) + 2000 + f)
        idx = np.arange(n, dtype=int)
        rng.shuffle(idx)

        if val_ratio <= 0:
            n_val = 0
        else:
            n_val = int(np.floor(n * float(val_ratio)))
            n_val = max(1, n_val) if n >= 2 else 0
            n_val = min(n_val, n - 1) if n >= 2 else 0

        val_idx = idx[:n_val]
        train_idx = idx[n_val:]
        yield Split(train_idx=train_idx, val_idx=val_idx)


def load_dataset(root: str, name: str):
    # 1) OGBG
    if name.lower().startswith(("ogbg-", "ogbg_")):
        name = name.lower().replace("_", "-")
        try:
            from ogb.graphproppred import PygGraphPropPredDataset
        except ImportError as e:
            raise ImportError("Please install ogb: pip install ogb") from e
        return PygGraphPropPredDataset(name=name, root=root)

    # 2) MoleculeNet (PyG)
    mol_names = {
        "BBBP",
        "BACE",
        "HIV",
        "ClinTox",
        "SIDER",
        "Tox21",
        "ToxCast",
        "ESOL",
        "FreeSolv",
        "Lipophilicity",
        "QM9",
    }
    if name in mol_names:
        from torch_geometric.datasets import MoleculeNet

        return MoleculeNet(root=root, name=name)

    # 3) fallback: TU
    return load_tu_dataset(root, name)


class _TUMergedDataset:
    """
    修复点(5)：
    - 对 TU 数据集同时“稳妥地”使用 node labels 与 node attributes：
      - ds_labels: use_node_attr=False（倾向得到 node labels）
      - ds_all:    use_node_attr=True（倾向得到 node attributes，且在多数 PyG 版本里会包含 labels+attrs）
    - 最终 x = [labels || attrs]（若存在）
    - 若仍无特征/特征过弱，则补 LocalDegreeProfile
    """

    def __init__(self, ds_labels: TUDataset, ds_all: TUDataset):
        self.ds_labels = ds_labels
        self.ds_all = ds_all

        self.num_classes = int(getattr(ds_all, "num_classes", 0))
        self._num_features: Optional[int] = None

    def __len__(self) -> int:
        return len(self.ds_all)

    @property
    def num_features(self) -> int:
        # best-effort（用于 meta）
        if self._num_features is None:
            if len(self) == 0:
                self._num_features = 0
            else:
                d0 = self[0]
                self._num_features = int(d0.x.size(-1)) if (getattr(d0, "x", None) is not None) else 0
        return int(self._num_features)

    def __getitem__(self, idx: int) -> Data:
        d_all = self.ds_all[idx]
        d_lbl = self.ds_labels[idx]

        x_lbl = getattr(d_lbl, "x", None)
        x_attr = None

        # 在 PyG 的 TU 处理里，通常 attrs 在前、labels 在后；use_node_attr=False 会去掉 attrs
        attr_dim = int(getattr(self.ds_all, "num_node_attributes", 0) or 0)
        if attr_dim > 0 and getattr(d_all, "x", None) is not None:
            if d_all.x.dim() == 2 and d_all.x.size(-1) >= attr_dim:
                x_attr = d_all.x[:, :attr_dim]

        if x_lbl is not None and x_attr is not None and x_lbl.size(0) != x_attr.size(0):
            raise RuntimeError(
                f"TU feature merge shape mismatch: x_lbl={tuple(x_lbl.size())}, x_attr={tuple(x_attr.size())}"
            )

        if x_lbl is None and x_attr is None:
            x = None
        elif x_lbl is None:
            x = x_attr
        elif x_attr is None or x_attr.numel() == 0:
            x = x_lbl
        else:
            x = torch.cat([x_lbl, x_attr], dim=-1)

        d_all.x = x

        # undirected + (optional) degree profile
        d_all = T.ToUndirected()(d_all)
        if d_all.x is None or d_all.x.numel() == 0 or d_all.x.size(-1) <= 1:
            d_all = T.LocalDegreeProfile()(d_all)

        return d_all


def load_tu_dataset(root: str, name: str):
    """
    TU datasets aliases:
      PTC -> PTC_MR
      IMDB-B -> IMDB-BINARY
      IMDB-M -> IMDB-MULTI
      PROTEIN -> PROTEINS
    """
    alias = {
        "PTC": "PTC_MR",
        "IMDB-B": "IMDB-BINARY",
        "IMDB-M": "IMDB-MULTI",
        "PROTEIN": "PROTEINS",
    }
    pyg_name = alias.get(name, name)

    # 两份 dataset：labels-only 与 (labels+attrs 或 attrs-only)
    ds_labels = TUDataset(root, pyg_name, use_node_attr=False)
    ds_all = TUDataset(root, pyg_name, use_node_attr=True)

    return _TUMergedDataset(ds_labels=ds_labels, ds_all=ds_all)


class HGData(Data):
    """
    兼容你已保存的 .pt 文件里 pickled 的 utils.HGData。

    inc_*_index 是 [2, E]：
      - 第0行：node id（按 num_nodes 偏移）
      - 第1行：hyperedge id（按 num_hyperedges 偏移）

    注意：对 [2,E] 的 index，__inc__ 必须返回 [2,1] 才能广播。
    """

    def __inc__(self, key, value, *args, **kwargs):
        if (
            isinstance(value, torch.Tensor)
            and value.dim() == 2
            and value.size(0) == 2
            and key.startswith("inc_")
            and key.endswith("_index")
        ):
            num_nodes = int(self.num_nodes) if self.num_nodes is not None else 0
            if value.numel() == 0:
                num_hyperedges = 0
            else:
                num_hyperedges = int(value[1].max().item()) + 1

            # 关键修复：返回 [2,1]，与 [2,E] 广播相容
            return value.new_tensor([[num_nodes], [num_hyperedges]])

        return super().__inc__(key, value, *args, **kwargs)


def to_hg_data(data: Data) -> HGData:
    out = HGData()
    for k, v in data:
        out[k] = v
    return out


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)
