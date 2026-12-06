# bench_nci1_cost.py
from __future__ import annotations

import argparse
import gc
import json
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile
from torch_geometric.loader import DataLoader
from torch_geometric.utils import to_undirected

from utils import load_dataset, make_splits, set_seed, to_hg_data

# DV-HAT (your method)
from model import MultiViewHypergraphNet

# 7 baselines
from baselines.hg_gin import HGGinNet
from baselines.gat import GATNet
from baselines.gcn import GCNNet
from baselines.hypergcn import HyperGCNNet
from baselines.dgcnn import DGCNNNet
from baselines.fine_tuning import GTuningNet, estimate_oracle_graphon
from baselines.heal import HEALNet


# -------------------------
# Data: build ego incidence for DV-HAT / HyperGCN
# -------------------------
def build_ego_incidence(edge_index: torch.Tensor, num_nodes: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Ego hyperedge: for each node i, hyperedge e_i = {i} ∪ N(i)
    incidence: (node=j, hyperedge=i)
    """
    edge_index = to_undirected(edge_index, num_nodes=int(num_nodes))
    src = edge_index[1].contiguous()
    dst = edge_index[0].contiguous()
    self_idx = torch.arange(int(num_nodes), device=edge_index.device)
    src = torch.cat([src, self_idx], dim=0)
    dst = torch.cat([dst, self_idx], dim=0)
    return src.long(), dst.long()


def prepare_data_list(ds) -> List:
    out = []
    for i in range(len(ds)):
        d = ds[i]
        d = to_hg_data(d)  # important: batching offsets for inc_*_index

        if d.x is None:
            raise ValueError("Dataset returns data.x=None; DV-HAT/most baselines require node features.")

        # ensure label dtype/shape
        if d.y is not None:
            d.y = d.y.view(-1).to(torch.long)

        # add ego incidence (needed by DV-HAT; also used by HyperGCN if present)
        n = int(d.num_nodes)
        ego_src, ego_dst = build_ego_incidence(d.edge_index, n)
        d.inc_ego_index = torch.stack([ego_src, ego_dst], dim=0)
        d.inc_ego_w = torch.ones((ego_src.size(0),), dtype=torch.float, device=d.edge_index.device)
        d.num_hyperedges_ego = n

        out.append(d)
    return out


def infer_num_classes(data_list: List) -> int:
    ys = []
    for d in data_list:
        if d.y is None or d.y.numel() == 0:
            continue
        ys.append(int(d.y.view(-1)[0].item()))
    if not ys:
        raise ValueError("Cannot infer num_classes: no valid y found.")
    return int(np.max(ys) + 1)


def count_params(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def fmt_count(x: float) -> str:
    if np.isnan(x):
        return "nan"
    if x >= 1e9:
        return f"{x/1e9:.3f}G"
    if x >= 1e6:
        return f"{x/1e6:.3f}M"
    if x >= 1e3:
        return f"{x/1e3:.3f}K"
    return f"{x:.0f}"


@torch.no_grad()
def measure_flops_one_step(step_fn: Callable[[], torch.Tensor], device: torch.device) -> float:
    """
    FLOPs via torch.profiler(with_flops=True).
    NOTE: only counts ops recognized by profiler's flop formulas.
    """
    # warm a single call (kernel caching, allocator, etc.)
    _ = step_fn()
    if device.type == "cuda":
        torch.cuda.synchronize()

    try:
        with profile(
            activities=[ProfilerActivity.CPU],
            record_shapes=True,
            with_flops=True,
        ) as prof:
            _ = step_fn()
    except TypeError:
        # older torch doesn't support with_flops
        return float("nan")

    total = 0.0
    for evt in prof.key_averages():
        f = getattr(evt, "flops", None)
        if f is None:
            continue
        try:
            total += float(f)
        except Exception:
            pass
    return float(total)


def benchmark_epoch_time(
    train_epoch_fn: Callable[[], None],
    device: torch.device,
    warmup_epochs: int,
    measure_epochs: int,
) -> float:
    times: List[float] = []
    total_epochs = int(warmup_epochs) + int(measure_epochs)

    for ep in range(total_epochs):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        train_epoch_fn()

        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        if ep >= warmup_epochs:
            times.append(dt)

    return float(np.mean(times)) if times else float("nan")


# -------------------------
# HEAL training utils (copied/minified from baseline.py to avoid extra deps)
# -------------------------
class HEALMemoryBank:
    def __init__(self, size: int, dim: int, device: torch.device):
        self.size = int(size)
        self.dim = int(dim)
        self.device = device
        self.s_bank = torch.zeros((self.size, self.dim), device=self.device)
        self.t_bank = torch.zeros((self.size, self.dim), device=self.device)
        self.ptr = 0
        self.full = False

    def __len__(self) -> int:
        return self.size if self.full else self.ptr

    @torch.no_grad()
    def enqueue(self, s: torch.Tensor, t: torch.Tensor) -> None:
        if s is None or t is None or s.numel() == 0:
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
    s_u: torch.Tensor,
    t_u: torch.Tensor,
    bank: HEALMemoryBank,
    tau: float = 0.5,
) -> torch.Tensor:
    device = s_u.device
    if s_u.numel() == 0 or t_u.numel() == 0 or len(bank) == 0:
        return torch.zeros((), device=device)

    sb, tb = bank.get()
    if sb.numel() == 0:
        return torch.zeros((), device=device)

    su = F.normalize(s_u, dim=-1, eps=1e-12)
    tu = F.normalize(t_u, dim=-1, eps=1e-12)
    sb = F.normalize(sb, dim=-1, eps=1e-12)
    tb = F.normalize(tb, dim=-1, eps=1e-12)

    logits_p = (su @ sb.t()) / max(1e-12, float(tau))
    logits_q = (tu @ tb.t()) / max(1e-12, float(tau))

    logP = F.log_softmax(logits_p, dim=-1)
    logQ = F.log_softmax(logits_q, dim=-1)
    P = logP.exp()
    Q = logQ.exp()

    kl_pq = (P * (logP - logQ)).sum(dim=-1)
    kl_qp = (Q * (logQ - logP)).sum(dim=-1)
    return 0.5 * (kl_pq + kl_qp).mean()


@torch.no_grad()
def heal_prefill_memory_bank(model: HEALNet, labeled_loader: DataLoader, device: torch.device, bank: HEALMemoryBank):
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


def stratified_label_unlabel_split(
    train_idx: np.ndarray,
    labels: np.ndarray,
    label_rate: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    if label_rate <= 0:
        raise ValueError("label_rate must be > 0")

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
            n_lab = max(1, n_lab)
            n_lab = min(n_lab, n)

        labeled_list.append(idx_c[:n_lab])
        unlabeled_list.append(idx_c[n_lab:])

    labeled_idx = np.concatenate(labeled_list) if labeled_list else np.array([], dtype=np.int64)
    unlabeled_idx = np.concatenate(unlabeled_list) if unlabeled_list else np.array([], dtype=np.int64)
    rng.shuffle(labeled_idx)
    rng.shuffle(unlabeled_idx)
    return labeled_idx.astype(np.int64), unlabeled_idx.astype(np.int64)


# -------------------------
# Train epoch factories
# -------------------------
def make_train_epoch_supervised(model, loader, optimizer, device) -> Callable[[], None]:
    def _run():
        model.train()
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            y = batch.y.view(-1)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()

    return _run


def make_train_epoch_dvhat(model, loader, optimizer, device, cl_weight: float) -> Callable[[], None]:
    def _run():
        model.train()
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)

            if cl_weight > 0:
                logits, aux = model(batch, return_aux=True)
                sup = F.cross_entropy(logits, batch.y.view(-1))
                loss = sup + float(cl_weight) * aux["cl_loss"]
            else:
                logits = model(batch)
                loss = F.cross_entropy(logits, batch.y.view(-1))

            loss.backward()
            optimizer.step()

    return _run


def make_train_epoch_gtuning(model: GTuningNet, loader, optimizer, device, gt_lambda: float) -> Callable[[], None]:
    def _run():
        model.train()
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, aux = model.forward_with_aux(batch)
            sup = F.cross_entropy(logits, batch.y.view(-1))
            loss = sup + float(gt_lambda) * aux
            loss.backward()
            optimizer.step()

    return _run


def make_train_epoch_heal(
    model: HEALNet,
    labeled_loader: DataLoader,
    unlabeled_loader: Optional[DataLoader],
    optimizer,
    device,
    bank: HEALMemoryBank,
    beta: float,
    tau: float,
) -> Callable[[], None]:
    def _run():
        model.train()
        it_u = iter(unlabeled_loader) if unlabeled_loader is not None else None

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

            logits_l, s_l, t_l = model(batch_l, return_embeddings=True)
            sup_loss = F.cross_entropy(logits_l, y)

            con_loss = torch.zeros((), device=device)
            if batch_u is not None and float(beta) > 0 and len(bank) > 0:
                _, s_u, t_u = model(batch_u, return_embeddings=True)
                con_loss = heal_relational_consistency_loss(s_u, t_u, bank, tau=float(tau))

            loss = sup_loss + float(beta) * con_loss
            loss.backward()
            optimizer.step()

            bank.enqueue(s_l, t_l)

    return _run


# -------------------------
# One-step FLOPs step factories
# -------------------------
def make_step_supervised(model, batch_on_device) -> Callable[[], torch.Tensor]:
    def _step():
        logits = model(batch_on_device)
        loss = F.cross_entropy(logits, batch_on_device.y.view(-1))
        return loss

    return _step


def make_step_dvhat(model, batch_on_device, cl_weight: float) -> Callable[[], torch.Tensor]:
    def _step():
        if cl_weight > 0:
            logits, aux = model(batch_on_device, return_aux=True)
            sup = F.cross_entropy(logits, batch_on_device.y.view(-1))
            return sup + float(cl_weight) * aux["cl_loss"]
        logits = model(batch_on_device)
        return F.cross_entropy(logits, batch_on_device.y.view(-1))

    return _step


def make_step_gtuning(model: GTuningNet, batch_on_device, gt_lambda: float) -> Callable[[], torch.Tensor]:
    def _step():
        logits, aux = model.forward_with_aux(batch_on_device)
        sup = F.cross_entropy(logits, batch_on_device.y.view(-1))
        return sup + float(gt_lambda) * aux

    return _step


def make_step_heal(
    model: HEALNet,
    batch_l,
    batch_u: Optional,
    bank: HEALMemoryBank,
    beta: float,
    tau: float,
) -> Callable[[], torch.Tensor]:
    def _step():
        logits_l, s_l, t_l = model(batch_l, return_embeddings=True)
        sup = F.cross_entropy(logits_l, batch_l.y.view(-1))
        con = torch.zeros((), device=sup.device)
        if batch_u is not None and float(beta) > 0 and len(bank) > 0:
            _, s_u, t_u = model(batch_u, return_embeddings=True)
            con = heal_relational_consistency_loss(s_u, t_u, bank, tau=float(tau))
        return sup + float(beta) * con

    return _step


@dataclass
class ResultRow:
    model: str
    params: int
    flops: float
    epoch_time_sec: float


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=str, default="./data/TUDataset")
    p.add_argument("--dataset", type=str, default="NCI1")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val_ratio", type=float, default=0.2)

    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=0)

    p.add_argument("--warmup_epochs", type=int, default=10)
    p.add_argument("--measure_epochs", type=int, default=10)

    # shared-ish hparams
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--attn_dropout", type=float, default=0.1)

    # DV-HAT
    p.add_argument("--dv_views", type=str, default="ego,knn")
    p.add_argument("--dv_fusion", type=str, default="gate", choices=["gate", "concat", "attn", "mlp"])
    p.add_argument("--dv_knn_mode", type=str, default="static", choices=["static", "layer"])
    p.add_argument("--dv_k", type=int, default=19, help="kNN k for DV-HAT (NCI1 default: int(0.6*32)=19)")
    p.add_argument("--dv_lambda_knn", type=float, default=1.0)
    p.add_argument("--dv_knn_tau", type=float, default=-1.0, help="<0 means None")
    p.add_argument("--dv_knn_mutual", action="store_true")
    p.add_argument("--dv_cl", type=str, default="mv_gcl", choices=["none", "mv_gcl"])
    p.add_argument("--dv_cl_weight", type=float, default=0.3)
    p.add_argument("--dv_cl_proj_dim", type=int, default=128)
    p.add_argument("--dv_cl_temp", type=float, default=0.2)
    p.add_argument("--dv_cl_source", type=str, default="msg", choices=["msg", "h+msg"])

    # HG-GIN
    p.add_argument("--hg_gin_k", type=int, default=2)
    p.add_argument("--hg_gin_knn_dynamic", action="store_true", help="default False => static kNN in HG-GIN")
    p.set_defaults(hg_gin_knn_dynamic=False)
    p.add_argument("--hg_gin_mlp_ratio", type=float, default=2.0)

    # DGCNN
    p.add_argument("--dgcnn_sp_k", type=int, default=30)

    # G-TUNING
    p.add_argument("--gt_lambda", type=float, default=0.1)
    p.add_argument("--gt_num_bases", type=int, default=32)
    p.add_argument("--gt_basis_size", type=int, default=30)
    p.add_argument("--gt_oracle_size", type=int, default=50)
    p.add_argument("--gt_oracle_method", type=str, default="avg", choices=["avg", "sgb"])
    p.add_argument("--gt_oracle_max_graphs", type=int, default=200)
    p.add_argument("--gt_coeff_gnn_layers", type=int, default=2)
    p.add_argument("--gt_gw_epsilon", type=float, default=5e-2)
    p.add_argument("--gt_gw_iters", type=int, default=8)
    p.add_argument("--gt_sinkhorn_iters", type=int, default=50)
    p.add_argument("--gt_detach_transport", action="store_true")
    p.set_defaults(gt_detach_transport=True)

    # HEAL
    p.add_argument("--heal_label_rate", type=float, default=0.1)
    p.add_argument("--heal_hyperedges", type=int, default=32)
    p.add_argument("--heal_beta", type=float, default=0.01)
    p.add_argument("--heal_tau", type=float, default=0.5)
    p.add_argument("--heal_memory_size", type=int, default=256)
    p.add_argument("--heal_gnn_layers", type=int, default=3)
    p.add_argument("--heal_line_layers", type=int, default=1)

    p.add_argument("--out_json", type=str, default="", help="optional: save results to json")
    args = p.parse_args()

    set_seed(args.seed)

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    print(f"[Env] torch={torch.__version__} device={device}")

    # load NCI1 (TU) with robust x handling (labels+attrs merge + degree profile fallback)
    ds = load_dataset(args.root, args.dataset)
    data_list = prepare_data_list(ds)

    num_classes = infer_num_classes(data_list)
    in_dim = int(data_list[0].x.size(-1))
    print(f"[Data] dataset={args.dataset} graphs={len(data_list)} in_dim={in_dim} num_classes={num_classes}")

    # single stratified split (no k-fold)
    labels = np.array([int(d.y.view(-1)[0].item()) for d in data_list], dtype=np.int64)
    split = next(make_splits(labels, folds=1, seed=args.seed, val_ratio=float(args.val_ratio)))
    train_set = [data_list[i] for i in split.train_idx.tolist()]
    val_set = [data_list[i] for i in split.val_idx.tolist()]
    print(f"[Split] train={len(train_set)} val={len(val_set)} (val_ratio={args.val_ratio})")

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)

    # sample a batch for FLOPs measurement
    sample_batch = next(iter(train_loader)).to(device)

    results: List[ResultRow] = []

    def cleanup():
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # -------------------------
    # 0) DV-HAT
    # -------------------------
    dv_views = [v.strip() for v in args.dv_views.split(",") if v.strip()]
    dv_cl_weight = float(args.dv_cl_weight) if args.dv_cl != "none" else 0.0

    model = MultiViewHypergraphNet(
        in_dim=in_dim,
        hidden_dim=args.hidden_dim,
        out_dim=num_classes,
        layers=args.layers,
        heads=args.heads,
        views=dv_views,
        k=int(args.dv_k),
        knn_tau=None if args.dv_knn_tau < 0 else float(args.dv_knn_tau),
        knn_mutual=bool(args.dv_knn_mutual),
        knn_mode=str(args.dv_knn_mode),
        lambda_knn=float(args.dv_lambda_knn),
        fusion=str(args.dv_fusion),
        # contrastive
        cl=str(args.dv_cl),
        cl_temp=float(args.dv_cl_temp),
        cl_proj_dim=int(args.dv_cl_proj_dim),
        cl_source=str(args.dv_cl_source),
        cl_from="last",
        # regularization
        dropout=float(args.dropout),
        attn_dropout=float(args.attn_dropout),
        incidence_dropout=0.2,
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)

    train_epoch = make_train_epoch_dvhat(model, train_loader, opt, device, cl_weight=dv_cl_weight)

    model.eval()
    step_fn = make_step_dvhat(model, sample_batch, cl_weight=dv_cl_weight)
    flops = measure_flops_one_step(step_fn, device)
    model.train()

    t = benchmark_epoch_time(train_epoch, device, args.warmup_epochs, args.measure_epochs)

    results.append(ResultRow("DV-HAT", count_params(model), flops, t))
    del model, opt, train_epoch, step_fn
    cleanup()

    # -------------------------
    # 1) HG-GIN
    # -------------------------
    model = HGGinNet(
        in_dim=in_dim,
        hidden_dim=args.hidden_dim,
        num_classes=num_classes,
        num_layers=args.layers,
        heads=args.heads,
        k=int(args.hg_gin_k),
        dropout=float(args.dropout),
        attn_dropout=float(args.attn_dropout),
        mlp_ratio=float(args.hg_gin_mlp_ratio),
        readout="sum",
        jk="concat",
        knn_dynamic=bool(args.hg_gin_knn_dynamic),
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
    train_epoch = make_train_epoch_supervised(model, train_loader, opt, device)

    model.eval()
    step_fn = make_step_supervised(model, sample_batch)
    flops = measure_flops_one_step(step_fn, device)
    model.train()

    t = benchmark_epoch_time(train_epoch, device, args.warmup_epochs, args.measure_epochs)
    results.append(ResultRow("hg_gin", count_params(model), flops, t))
    del model, opt, train_epoch, step_fn
    cleanup()

    # -------------------------
    # 2) GAT
    # -------------------------
    model = GATNet(
        in_dim=in_dim,
        hidden_dim=args.hidden_dim,
        num_classes=num_classes,
        num_layers=args.layers,
        heads=args.heads,
        dropout=float(args.dropout),
        attn_dropout=float(args.attn_dropout),
        readout="sum",
        jk="concat",
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
    train_epoch = make_train_epoch_supervised(model, train_loader, opt, device)

    model.eval()
    step_fn = make_step_supervised(model, sample_batch)
    flops = measure_flops_one_step(step_fn, device)
    model.train()

    t = benchmark_epoch_time(train_epoch, device, args.warmup_epochs, args.measure_epochs)
    results.append(ResultRow("gat", count_params(model), flops, t))
    del model, opt, train_epoch, step_fn
    cleanup()

    # -------------------------
    # 3) GCN
    # -------------------------
    model = GCNNet(
        in_dim=in_dim,
        hidden_dim=args.hidden_dim,
        num_classes=num_classes,
        num_layers=args.layers,
        dropout=float(args.dropout),
        readout="sum",
        jk="concat",
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
    train_epoch = make_train_epoch_supervised(model, train_loader, opt, device)

    model.eval()
    step_fn = make_step_supervised(model, sample_batch)
    flops = measure_flops_one_step(step_fn, device)
    model.train()

    t = benchmark_epoch_time(train_epoch, device, args.warmup_epochs, args.measure_epochs)
    results.append(ResultRow("gcn", count_params(model), flops, t))
    del model, opt, train_epoch, step_fn
    cleanup()

    # -------------------------
    # 4) HyperGCN
    # -------------------------
    model = HyperGCNNet(
        in_dim=in_dim,
        hidden_dim=args.hidden_dim,
        num_classes=num_classes,
        num_layers=args.layers,
        dropout=float(args.dropout),
        readout="sum",
        jk="concat",
        mode="mediators",
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
    train_epoch = make_train_epoch_supervised(model, train_loader, opt, device)

    model.eval()
    step_fn = make_step_supervised(model, sample_batch)
    flops = measure_flops_one_step(step_fn, device)
    model.train()

    t = benchmark_epoch_time(train_epoch, device, args.warmup_epochs, args.measure_epochs)
    results.append(ResultRow("hypergcn", count_params(model), flops, t))
    del model, opt, train_epoch, step_fn
    cleanup()

    # -------------------------
    # 5) DGCNN
    # -------------------------
    model = DGCNNNet(
        in_dim=in_dim,
        hidden_dim=args.hidden_dim,
        num_classes=num_classes,
        num_layers=max(2, int(args.layers)),
        k=int(args.dgcnn_sp_k),
        dropout=float(args.dropout),
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
    train_epoch = make_train_epoch_supervised(model, train_loader, opt, device)

    model.eval()
    step_fn = make_step_supervised(model, sample_batch)
    flops = measure_flops_one_step(step_fn, device)
    model.train()

    t = benchmark_epoch_time(train_epoch, device, args.warmup_epochs, args.measure_epochs)
    results.append(ResultRow("dgcnn", count_params(model), flops, t))
    del model, opt, train_epoch, step_fn
    cleanup()

    # -------------------------
    # 6) G-TUNING
    # -------------------------
    # estimate oracle graphon using a subset of train graphs (one-time, not included in epoch timing)
    oracle_graphs = train_set[: min(len(train_set), int(args.gt_oracle_max_graphs))]
    W_oracle = estimate_oracle_graphon(
        graphs=oracle_graphs,
        size=int(args.gt_oracle_size),
        method=str(args.gt_oracle_method),
        device=device,
        make_undirected=True,
        outer_iters=10,
        gw_epsilon=float(args.gt_gw_epsilon),
        gw_iters=int(args.gt_gw_iters),
        sinkhorn_iters=int(args.gt_sinkhorn_iters),
    )

    model = GTuningNet(
        in_dim=in_dim,
        hidden_dim=args.hidden_dim,
        num_classes=num_classes,
        num_layers=args.layers,
        dropout=float(args.dropout),
        readout="sum",
        jk="concat",
        gt_num_bases=int(args.gt_num_bases),
        gt_basis_size=int(args.gt_basis_size),
        gt_oracle_size=int(args.gt_oracle_size),
        gt_coeff_gnn_layers=int(args.gt_coeff_gnn_layers),
        gt_mlp_ratio=2.0,
        gw_epsilon=float(args.gt_gw_epsilon),
        gw_iters=int(args.gt_gw_iters),
        sinkhorn_iters=int(args.gt_sinkhorn_iters),
        detach_transport=bool(args.gt_detach_transport),
    ).to(device)
    model.set_oracle_graphon(W_oracle)
    model.init_bases_from_graphs(oracle_graphs, seed=args.seed)

    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
    train_epoch = make_train_epoch_gtuning(model, train_loader, opt, device, gt_lambda=float(args.gt_lambda))

    model.eval()
    step_fn = make_step_gtuning(model, sample_batch, gt_lambda=float(args.gt_lambda))
    flops = measure_flops_one_step(step_fn, device)
    model.train()

    t = benchmark_epoch_time(train_epoch, device, args.warmup_epochs, args.measure_epochs)
    results.append(ResultRow("g_tuning", count_params(model), flops, t))
    del model, opt, train_epoch, step_fn, W_oracle
    cleanup()

    # -------------------------
    # 7) HEAL
    # -------------------------
    # single split already done; now split train into labeled/unlabeled
    train_idx = split.train_idx.astype(np.int64)
    lab_idx, unlab_idx = stratified_label_unlabel_split(
        train_idx=train_idx,
        labels=labels,
        label_rate=float(args.heal_label_rate),
        seed=args.seed + 17,
    )

    labeled_set = [data_list[i] for i in lab_idx.tolist()]
    unlabeled_set = [data_list[i] for i in unlab_idx.tolist()] if int(unlab_idx.size) > 0 else []

    labeled_loader = DataLoader(labeled_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    unlabeled_loader = (
        DataLoader(unlabeled_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
        if len(unlabeled_set) > 0
        else None
    )

    model = HEALNet(
        in_dim=in_dim,
        hidden_dim=args.hidden_dim,
        num_classes=num_classes,
        gnn_layers=int(args.heal_gnn_layers),
        num_hyperedges=int(args.heal_hyperedges),
        line_layers=int(args.heal_line_layers),
        dropout=float(args.dropout),
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
    bank = HEALMemoryBank(size=int(args.heal_memory_size), dim=int(args.hidden_dim), device=device)
    heal_prefill_memory_bank(model, labeled_loader, device, bank)

    train_epoch = make_train_epoch_heal(
        model=model,
        labeled_loader=labeled_loader,
        unlabeled_loader=unlabeled_loader,
        optimizer=opt,
        device=device,
        bank=bank,
        beta=float(args.heal_beta),
        tau=float(args.heal_tau),
    )

    # FLOPs step: use one labeled batch (+ one unlabeled batch if exists)
    batch_l = next(iter(labeled_loader)).to(device)
    batch_u = next(iter(unlabeled_loader)).to(device) if unlabeled_loader is not None else None

    model.eval()
    step_fn = make_step_heal(model, batch_l, batch_u, bank, beta=float(args.heal_beta), tau=float(args.heal_tau))
    flops = measure_flops_one_step(step_fn, device)
    model.train()

    t = benchmark_epoch_time(train_epoch, device, args.warmup_epochs, args.measure_epochs)
    results.append(ResultRow("heal", count_params(model), flops, t))
    del model, opt, train_epoch, step_fn, bank, batch_l, batch_u
    cleanup()

    # -------------------------
    # Print + save
    # -------------------------
    print("\n==== NCI1 Cost Benchmark (no k-fold) ====")
    print(f"warmup={args.warmup_epochs} measure={args.measure_epochs} batch_size={args.batch_size} device={device}")
    print("")
    print(f"{'Model':<10} | {'Params':>10} | {'FLOPs/step':>12} | {'sec/epoch':>10}")
    print("-" * 55)
    for r in results:
        print(f"{r.model:<10} | {fmt_count(r.params):>10} | {fmt_count(r.flops):>12} | {r.epoch_time_sec:>10.4f}")

    if args.out_json.strip():
        obj = {
            "dataset": args.dataset,
            "device": str(device),
            "batch_size": int(args.batch_size),
            "warmup_epochs": int(args.warmup_epochs),
            "measure_epochs": int(args.measure_epochs),
            "rows": [
                {
                    "model": r.model,
                    "params": int(r.params),
                    "flops_per_step": float(r.flops),
                    "epoch_time_sec": float(r.epoch_time_sec),
                }
                for r in results
            ],
        }
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
        print(f"\n[Saved] {args.out_json}")


if __name__ == "__main__":
    main()