import argparse
import json
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from model import MultiViewHypergraphNet
from utils import set_seed, make_splits, make_random_splits


k = {
    "MUTAG": 20,
    "PROTEINS": 72,
    "PTC_MR": 14,
    "NCI1": 32,
    "COLLAB": 2457,
    "IMDB-BINARY": 96,
    "IMDB-MULTI": 66,
    "ogbg_molbbbp": 26,
    "ogbg_molbace": 37,
}

SUPPORTED_VIEWS = {"ego", "knn"}


class TxtLogger:
    """
    Write-only logger to a txt file.
    - tee(): write to file and stdout
    - write(): write to file only
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = self.path.open("w", encoding="utf-8")

    def write(self, msg: str = ""):
        self.f.write(msg + "\n")
        self.f.flush()

    def tee(self, msg: str = ""):
        print(msg)
        self.write(msg)

    def close(self):
        try:
            self.f.flush()
        finally:
            self.f.close()


def _sanitize_filename(s: str) -> str:
    out = []
    for ch in s:
        if ch.isalnum() or ch in ("-", "_", "."):
            out.append(ch)
        else:
            out.append("-")
    name = "".join(out)
    while "--" in name:
        name = name.replace("--", "-")
    return name.strip("-")


def _make_run_log_path(args, views_list: List[str]) -> Path:
    log_dir = Path(getattr(args, "log_dir", "./results"))
    log_dir.mkdir(parents=True, exist_ok=True)

    log_name = getattr(args, "log_name", "") or ""
    if log_name.strip():
        p = Path(log_name)
        if p.suffix.lower() != ".txt":
            p = p.with_suffix(".txt")
        if str(p.parent) == ".":
            p = log_dir / p.name
        return p

    ts = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    uid = uuid.uuid4().hex[:8]
    views = "-".join(views_list) if views_list else "none"

    base = (
        f"train_{args.dataset}"
        f"_views-{views}"
        f"_fusion-{args.fusion}"
        f"_cl-{args.cl}"
        f"_seed-{args.seed}"
        f"_{ts}_{uid}.txt"
    )
    base = _sanitize_filename(base)
    return log_dir / base


def _state_dict_to_cpu(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    # 把最优模型权重存到 CPU，避免占用 GPU 显存
    sd = model.state_dict()
    return {k: v.detach().cpu().clone() for k, v in sd.items()}


def load_preprocessed(data_path: str):
    # 兼容不同 torch 版本：是否支持 weights_only 参数
    try:
        obj = torch.load(data_path, map_location="cpu", weights_only=False)
    except TypeError:
        obj = torch.load(data_path, map_location="cpu")
    data_list = obj["data_list"]
    meta = obj.get("meta", {})
    return data_list, meta


def _infer_task_spec(data_list, meta: Dict) -> Dict:
    """
    修复点(6)：支持多任务/缺失标签
    - multiclass: y 是标量（每图一个类别）
    - multilabel: y 是向量（每图 T 个二分类任务，缺失为 -1 或 NaN）
    """
    if len(data_list) == 0:
        raise ValueError("Empty data_list.")

    y0 = data_list[0].y
    if y0 is None:
        raise ValueError("data.y is None for the first graph.")

    y0 = y0.view(-1)
    num_tasks = int(y0.numel())

    # meta 优先（若有）
    task_type = str(meta.get("task_type", "")).strip().lower()
    if task_type in ("multiclass", "multilabel"):
        pass
    else:
        task_type = "multiclass" if num_tasks <= 1 else "multilabel"

    if task_type == "multiclass":
        # infer num_classes
        num_classes = meta.get("num_classes", None)
        if num_classes is None or int(num_classes) <= 0:
            # 从 y 推断（忽略缺失：NaN / <0）
            ys = torch.stack([d.y.view(-1)[0].to(torch.float) for d in data_list], dim=0)
            valid = torch.isfinite(ys) & (ys >= 0)
            if not bool(valid.any().item()):
                raise ValueError("Cannot infer num_classes: no valid labels found in data_list.")
            num_classes = int(ys[valid].max().item() + 1)

        return {
            "task_type": "multiclass",
            "num_tasks": 1,
            "out_dim": int(num_classes),
            "metric_name": "acc",
        }

    # multilabel
    return {
        "task_type": "multilabel",
        "num_tasks": num_tasks,
        "out_dim": int(num_tasks),
        "metric_name": "ml_acc",
    }


def _filter_unlabeled_graphs(data_list, task_type: str):
    """
    (6) 避免全缺失标签的图进入训练（否则 loss/metric denom=0）。
    """
    out = []
    if task_type == "multiclass":
        for d in data_list:
            y = d.y
            if y is None:
                continue
            y = y.view(-1).to(torch.float)
            if y.numel() != 1:
                continue
            if torch.isfinite(y[0]) and (y[0].item() >= 0):
                out.append(d)
        return out

    # multilabel
    for d in data_list:
        y = d.y
        if y is None:
            continue
        y = y.view(-1).to(torch.float)
        valid = torch.isfinite(y) & (y != -1)
        if bool(valid.any().item()):
            out.append(d)
    return out


def _compute_supervised_sums(
    logits: torch.Tensor,
    y: torch.Tensor,
    task_type: str,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    返回：(loss_sum, denom, correct_sum)
    - multiclass: denom=有效图数，correct_sum=正确图数
    - multilabel: denom=有效标签条目数，correct_sum=正确条目数（micro）
    """
    device = logits.device

    if task_type == "multiclass":
        # y -> [B]
        y = y.view(y.size(0), -1)
        if y.size(1) != 1:
            raise ValueError(f"multiclass expects y with 1 task, got y.shape={tuple(y.size())}")
        y1 = y[:, 0].to(torch.float)

        valid = torch.isfinite(y1) & (y1 >= 0)
        denom = valid.sum().to(torch.long)

        if int(denom.item()) == 0:
            return (
                torch.zeros((), device=device),
                torch.zeros((), device=device, dtype=torch.long),
                torch.zeros((), device=device),
            )

        yv = y1[valid].to(torch.long)
        lv = logits[valid]

        loss_sum = F.cross_entropy(lv, yv, reduction="sum")
        correct_sum = (lv.argmax(dim=-1) == yv).to(torch.float).sum()
        return loss_sum, denom, correct_sum

    # multilabel
    y = y.view(y.size(0), -1).to(torch.float)  # [B,T]
    if logits.dim() != 2 or logits.size(0) != y.size(0) or logits.size(1) != y.size(1):
        raise ValueError(
            f"multilabel expects logits [B,T] aligned with y [B,T], got logits={tuple(logits.size())}, y={tuple(y.size())}"
        )

    valid = torch.isfinite(y) & (y != -1)
    denom = valid.sum().to(torch.long)

    if int(denom.item()) == 0:
        return (
            torch.zeros((), device=device),
            torch.zeros((), device=device, dtype=torch.long),
            torch.zeros((), device=device),
        )

    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")  # [B,T]
    loss_sum = bce.masked_select(valid).sum()

    pred = (logits > 0).to(torch.float)
    correct_sum = ((pred == y).to(torch.float)).masked_select(valid).sum()
    return loss_sum, denom, correct_sum


def run_epoch(
    model: torch.nn.Module,
    loader,
    optimizer: Optional[torch.optim.Optimizer],
    device,
    train: bool,
    task_type: str,
    cl_weight: float = 0.0,
) -> Tuple[float, float, float, float]:
    """
    returns:
      avg_total_loss, avg_metric, avg_sup_loss, avg_cl_loss (cl_loss is unweighted)
    """
    if train:
        if optimizer is None:
            raise ValueError("optimizer must not be None when train=True")
        model.train()
        ctx = torch.enable_grad()
    else:
        model.eval()
        ctx = torch.inference_mode()

    sup_sum = 0.0
    sup_denom = 0  # graphs(for multiclass) or valid entries(for multilabel)
    correct_sum = 0.0

    cl_sum = 0.0
    graph_sum = 0

    with ctx:
        for data in loader:
            data = data.to(device)
            bs = int(data.num_graphs)
            graph_sum += bs

            y = data.y
            if y is None:
                # 跳过无监督标签的 batch（一般不会发生，因为已过滤）
                continue
            y = y.view(bs, -1)

            if train:
                optimizer.zero_grad(set_to_none=True)

            if train and cl_weight > 0:
                logits, aux = model(data, return_aux=True)
                cl = aux["cl_loss"]
                cl_val = float(cl.detach().item())
            else:
                logits = model(data)
                cl = torch.zeros((), device=logits.device)
                cl_val = 0.0

            loss_sum_t, denom_t, correct_t = _compute_supervised_sums(logits, y, task_type=task_type)

            if int(denom_t.item()) > 0:
                sup_sum += float(loss_sum_t.detach().item())
                sup_denom += int(denom_t.detach().item())
                correct_sum += float(correct_t.detach().item())

            # 使用 mean loss 做反传（稳定）
            if int(denom_t.item()) > 0:
                sup_mean = loss_sum_t / denom_t.to(loss_sum_t.dtype)
            else:
                sup_mean = torch.zeros((), device=logits.device)

            loss = sup_mean + cl_weight * cl

            if train:
                loss.backward()
                optimizer.step()

            cl_sum += cl_val * bs

    avg_sup = sup_sum / max(1, sup_denom)
    avg_metric = correct_sum / max(1, sup_denom)
    avg_cl = cl_sum / max(1, graph_sum)
    avg_total = avg_sup + cl_weight * avg_cl
    return float(avg_total), float(avg_metric), float(avg_sup), float(avg_cl)


def parse_views(s: str) -> List[str]:
    views = [v.strip() for v in s.split(",") if v.strip()]
    if not views:
        raise ValueError("Empty --views. Supported: ego,knn")

    # 去重（保序）
    out: List[str] = []
    for v in views:
        if v not in out:
            out.append(v)

    bad = [v for v in out if v not in SUPPORTED_VIEWS]
    if bad:
        raise ValueError(f"Unsupported views: {bad}. Supported views are: {sorted(SUPPORTED_VIEWS)}")
    return out


def train_eval(args) -> Dict:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_list, meta = load_preprocessed(args.data_path)
    if len(data_list) == 0:
        raise ValueError("Empty data_list loaded from data_path.")

    task = _infer_task_spec(data_list, meta)
    task_type = task["task_type"]
    metric_name = task["metric_name"]
    out_dim = int(task["out_dim"])

    # (6) 过滤全缺失标签图
    data_list = _filter_unlabeled_graphs(data_list, task_type=task_type)
    if len(data_list) == 0:
        raise ValueError("After filtering unlabeled graphs, data_list becomes empty.")

    in_dim = int(data_list[0].x.size(-1))

    views = parse_views(args.views)

    # splits
    if task_type == "multiclass":
        labels = np.array([int(d.y.view(-1)[0].item()) for d in data_list], dtype=int)
        split_gen = make_splits(labels, folds=args.folds, seed=args.seed, val_ratio=args.val_ratio)
    else:
        split_gen = make_random_splits(len(data_list), folds=args.folds, seed=args.seed, val_ratio=args.val_ratio)

    # txt logger
    log_enabled = not getattr(args, "no_log_txt", False)
    logger = None
    log_path = None
    if log_enabled:
        log_path = _make_run_log_path(args, views)
        logger = TxtLogger(log_path)
        logger.tee(f"[Log] Writing training log to: {log_path.resolve()}")
        logger.write("")
        logger.write("========== Run Info ==========")
        logger.write(f"Timestamp: {datetime.now().isoformat(timespec='seconds')}")
        logger.write(f"Cmd: {' '.join(sys.argv)}")
        logger.write("Args:")
        logger.write(json.dumps(vars(args), indent=2, ensure_ascii=False))
        logger.write("Meta:")
        logger.write(json.dumps(meta, indent=2, ensure_ascii=False))
        logger.write("")
        logger.write(f"Task: {task_type}, out_dim={out_dim}, metric={metric_name}")
        logger.write("NOTE: This script DOES NOT use a test set.")
        logger.write(f"      Final metric = mean(best val_{metric_name} per fold).")
        logger.write("==============================")
        logger.write("")

    def tee(msg: str = ""):
        if logger is None:
            print(msg)
        else:
            logger.tee(msg)

    def write(msg: str = ""):
        if logger is not None:
            logger.write(msg)

    fold_best_val = []

    # k baseline（若数据集不在字典里，给个保守默认值避免 KeyError）
    dataset_key = args.dataset
    if dataset_key.lower().startswith(("ogbg-", "ogbg_")):
        dataset_key = dataset_key.lower().replace("-", "_")
    base_k = int(k.get(dataset_key, 20))
    k_eff = int(args.k_weight * base_k)

    try:
        for fold_id, split in enumerate(split_gen, start=1):
            train_set = [data_list[i] for i in split.train_idx.tolist()]
            val_set = [data_list[i] for i in split.val_idx.tolist()]

            train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
            val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

            fusion_hidden = None if args.fusion_hidden <= 0 else int(args.fusion_hidden)
            cl_weight = float(args.cl_weight) if (args.cl != "none" and args.cl_weight > 0) else 0.0

            model = MultiViewHypergraphNet(
                in_dim=in_dim,
                hidden_dim=args.hidden_dim,
                out_dim=out_dim,
                layers=args.layers,
                heads=args.heads,
                views=views,
                k=k_eff,
                knn_tau=None if args.knn_tau < 0 else float(args.knn_tau),
                knn_mutual=args.knn_mutual,
                knn_mode=args.knn_mode,
                lambda_knn=args.lambda_knn,
                fusion=args.fusion,
                fusion_hidden=fusion_hidden,
                # contrastive
                cl=args.cl,
                cl_temp=args.cl_temp,
                cl_proj_dim=args.cl_proj_dim,
                cl_source=args.cl_source,
                cl_from="last",
                # regularization
                dropout=args.dropout,
                attn_dropout=args.attn_dropout,
                incidence_dropout=args.incidence_dropout,
            ).to(device)

            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

            best_val = -1e9
            best_epoch = -1
            bad = 0
            best_state = None  # CPU state_dict

            tee(
                f"\n[Fold {fold_id}/{args.folds}] "
                f"train={len(train_set)} val={len(val_set)} "
                f"task={task_type} metric={metric_name} "
                f"views={views} fusion={args.fusion} cl={args.cl}(w={cl_weight})"
            )
            write(
                f"epoch,train_loss,train_{metric_name},train_sup,train_cl,"
                f"val_loss,val_{metric_name},improved,bad,best_val,best_epoch"
            )

            pbar = tqdm(range(1, args.epochs + 1), desc=f"Fold {fold_id}/{args.folds}", leave=False)
            for epoch in pbar:
                tr_loss, tr_met, tr_sup, tr_cl = run_epoch(
                    model,
                    train_loader,
                    optimizer,
                    device,
                    train=True,
                    task_type=task_type,
                    cl_weight=cl_weight,
                )
                va_loss, va_met, _, _ = run_epoch(
                    model,
                    val_loader,
                    optimizer=None,
                    device=device,
                    train=False,
                    task_type=task_type,
                    cl_weight=0.0,
                )

                improved = va_met > best_val
                if improved:
                    best_val = va_met
                    best_epoch = epoch
                    bad = 0
                    best_state = _state_dict_to_cpu(model)
                else:
                    bad += 1

                pbar.set_postfix({f"va_{metric_name}": f"{va_met:.3f}", "best": f"{best_val:.3f}", "bad": bad})

                write(
                    f"{epoch},{tr_loss:.6f},{tr_met:.6f},{tr_sup:.6f},{tr_cl:.6f},"
                    f"{va_loss:.6f},{va_met:.6f},{int(improved)},{bad},"
                    f"{best_val:.6f},{best_epoch}"
                )

                if bad >= args.patience:
                    write(f"# early_stop at epoch={epoch}, best_epoch={best_epoch}, best_val={best_val:.6f}")
                    break

            if best_state is None:
                raise RuntimeError("best_state is None (unexpected).")

            # 训练结束后：加载验证最优 checkpoint，再评一次 val 作为该 fold 的最终 metric
            model.load_state_dict(best_state)
            va_loss2, va_met2, _, _ = run_epoch(
                model,
                val_loader,
                optimizer=None,
                device=device,
                train=False,
                task_type=task_type,
                cl_weight=0.0,
            )

            fold_best_val.append(va_met2)

            tee(f"[Fold {fold_id}] best_epoch={best_epoch} best_val_{metric_name}={va_met2:.4f}")
            write(f"# fold_result best_epoch={best_epoch} best_val_{metric_name}={va_met2:.6f} val_loss={va_loss2:.6f}")

        mean_val = float(np.mean(fold_best_val))
        std_val = float(np.std(fold_best_val))

        tee(
            f"\nDataset={args.dataset} task={task_type} views={views} fusion={args.fusion} cl={args.cl}(w={cl_weight})\n"
            f"{metric_name.upper()} (mean best val over folds): {mean_val:.4f} ± {std_val:.4f}"
        )

        if logger is not None:
            logger.write("")
            logger.write("========== Final Summary ==========")
            logger.write(f"metric={metric_name}")
            logger.write(f"mean_val={mean_val:.6f}")
            logger.write(f"std_val={std_val:.6f}")
            logger.write(f"fold_val={fold_best_val}")
            logger.write("===================================")

        return {
            "dataset": args.dataset,
            "task_type": task_type,
            "metric": metric_name,
            "views": views,
            "fusion": args.fusion,
            "cl": args.cl,
            "cl_weight": float(args.cl_weight) if (args.cl != "none" and args.cl_weight > 0) else 0.0,
            "mean_val": mean_val,
            "std_val": std_val,
            "fold_val": fold_best_val,
            # 兼容字段
            "mean_acc": mean_val if metric_name == "acc" else 0.0,
            "std_acc": std_val if metric_name == "acc" else 0.0,
            "fold_acc": fold_best_val if metric_name == "acc" else [],
            "log_txt_path": str(log_path) if log_path is not None else "",
        }

    finally:
        if logger is not None:
            logger.close()


def build_argparser():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=str, default="MUTAG")
    p.add_argument("--data_path", type=str, required=True)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--folds", type=int, default=10, help="number of repeated train/val splits")
    p.add_argument("--val_ratio", type=float, default=0.2, help="validation ratio (default 0.2 => 80/20 train/val)")

    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--patience", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=0)

    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=5e-4)

    # model
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--attn_dropout", type=float, default=0.1)
    p.add_argument("--incidence_dropout", type=float, default=0.2)

    # views (only ego/knn)
    p.add_argument("--views", type=str, default="ego,knn", help="comma-separated: ego,knn")

    # fusion
    p.add_argument("--fusion", type=str, default="gate", choices=["gate", "concat", "attn", "mlp"])
    p.add_argument("--fusion_hidden", type=int, default=0, help="for gate/mlp; <=0 means use dim")

    # contrastive learning
    p.add_argument("--cl", type=str, default="mv_gcl", choices=["none", "mv_gcl"])
    p.add_argument("--cl_weight", type=float, default=0.3)
    p.add_argument("--cl_temp", type=float, default=0.2)
    p.add_argument("--cl_proj_dim", type=int, default=128)
    p.add_argument("--cl_source", type=str, default="msg", choices=["msg", "h+msg"])

    # knn
    p.add_argument("--k_weight", type=float, default=0.6)
    p.add_argument("--knn_tau", type=float, default=0.0, help="<0 to disable")
    p.add_argument("--knn_mutual", action="store_true")
    p.add_argument("--knn_mode", type=str, default="static", choices=["static", "layer"])
    p.add_argument("--lambda_knn", type=float, default=1.0)

    # txt logging
    p.add_argument("--log_dir", type=str, default="./results", help="directory to save .txt logs")
    p.add_argument("--log_name", type=str, default="", help="optional fixed txt log filename (under log_dir if no path)")
    p.add_argument("--no_log_txt", action="store_true", help="disable txt logging")

    return p


def main():
    args = build_argparser().parse_args()
    res = train_eval(args)
    if res.get("log_txt_path"):
        print(f"[Done] txt log saved to: {res['log_txt_path']}")


if __name__ == "__main__":
    main()
