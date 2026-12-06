# ablation.py
import argparse
import csv
import copy
import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

from main import build_argparser, train_eval


class TxtLogger:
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


def _resolve_out_csv(args, log_dir: Path, ts: str, uid: str) -> Path:
    out_csv = Path(args.out_csv)

    # 保持旧行为：默认 "ablation.csv" 会自动改名到 log_dir 下的时间戳文件
    if args.out_csv == "ablation.csv":
        return log_dir / f"ablation_{args.dataset}_{ts}_{uid}.csv"

    # 若用户只给了文件名（无目录），默认放到 log_dir 下面
    if str(out_csv.parent) == ".":
        return log_dir / out_csv.name

    return out_csv


def _ablation_plan(args) -> List[Tuple[str, Dict]]:
    """
    只做三项消融（不再 sweep 其他废案）：
      1) w/o KNN : views=ego
      2) w/o Gate: fusion=concat
      3) w/o GCL : cl_weight=0
    可选 include_full: 额外跑 full setting 作为对照。
    """
    runs: List[Tuple[str, Dict]] = []

    if getattr(args, "include_full", False):
        runs.append(
            (
                "full",
                {
                    "views": "ego,knn",
                    "fusion": "gate",
                    "cl": "mv_gcl",
                    "cl_weight": float(args.cl_weight),
                },
            )
        )

    runs.extend(
        [
            (
                "wo_knn",
                {
                    "views": "ego",
                    "fusion": "gate",
                    "cl": "mv_gcl",
                    "cl_weight": float(args.cl_weight),
                },
            ),
            (
                "wo_gate",
                {
                    "views": "ego,knn",
                    "fusion": "concat",  # 用 concat 替代 gate
                    "cl": "mv_gcl",
                    "cl_weight": float(args.cl_weight),
                },
            ),
            (
                "wo_gcl",
                {
                    "views": "ego,knn",
                    "fusion": "gate",
                    "cl": "mv_gcl",
                    "cl_weight": 0.0,  # 仅将权重置 0 来关闭对比学习
                },
            ),
        ]
    )
    return runs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=str, default="PTC_MR")
    p.add_argument("--data_path", type=str, default="./hyperdata/PTC_MR_hyper.pt")

    # 只保留“固定”的对比学习超参（不做 sweep）
    p.add_argument("--cl_weight", type=float, default=0.3, help="full/wo_knn/wo_gate 使用；wo_gcl 会强制为 0")
    p.add_argument("--cl_temp", type=float, default=0.2)
    p.add_argument("--cl_proj_dim", type=int, default=128)
    p.add_argument("--cl_source", type=str, default="msg", choices=["msg", "h+msg"])

    # outputs
    p.add_argument("--log_dir", type=str, default="./results", help="directory to save .txt logs and csv")
    p.add_argument("--out_csv", type=str, default="ablation.csv", help="csv path; default will be auto-renamed")

    # optional: also run full setting
    p.add_argument("--include_full", action="store_true", help="also run full setting as a reference row")

    args = p.parse_args()

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    uid = uuid.uuid4().hex[:8]

    ablation_txt = log_dir / f"ablation_{args.dataset}_{ts}_{uid}.txt"
    logger = TxtLogger(ablation_txt)
    logger.tee(f"[Log] Writing ablation summary to: {ablation_txt.resolve()}")

    out_csv = _resolve_out_csv(args, log_dir=log_dir, ts=ts, uid=uid)

    logger.write("")
    logger.write("========== Ablation Config ==========")
    logger.write(f"Timestamp: {datetime.now().isoformat(timespec='seconds')}")
    logger.write(json.dumps(vars(args), indent=2, ensure_ascii=False))
    logger.write(f"CSV out: {out_csv.resolve()}")
    logger.write("")
    logger.write("Ablations:")
    logger.write("  - wo_knn : views=ego")
    logger.write("  - wo_gate: fusion=concat (replace gate)")
    logger.write("  - wo_gcl : cl_weight=0.0 (disable GCL loss)")
    if args.include_full:
        logger.write("  - full   : views=ego,knn + fusion=gate + mv_gcl (cl_weight>0)")
    logger.write("")
    logger.write("NOTE: This project reports mean(best val_metric per fold) as final metric.")
    logger.write("      (No test set is used.)")
    logger.write("=====================================")
    logger.write("")

    # 基础训练参数全部沿用 main.build_argparser 的默认值
    base = build_argparser().parse_args(["--data_path", args.data_path, "--dataset", args.dataset])
    base.log_dir = str(log_dir)
    base.no_log_txt = False  # keep per-run logs

    # 固定 CL 超参（是否生效由 cl_weight 决定；wo_gcl 会覆盖为 0）
    base.cl = "mv_gcl"
    base.cl_temp = float(args.cl_temp)
    base.cl_proj_dim = int(args.cl_proj_dim)
    base.cl_source = str(args.cl_source)

    plan = _ablation_plan(args)

    rows: List[Dict] = []
    run_id = 0

    for setting, overrides in plan:
        run_id += 1
        run_args = copy.deepcopy(base)

        run_args.views = overrides["views"]
        run_args.fusion = overrides["fusion"]
        run_args.cl = overrides.get("cl", "mv_gcl")
        run_args.cl_weight = float(overrides["cl_weight"])

        # 给每个 run 一个“可读”的固定日志名（否则 wo_gcl 跟 full 的 auto 名字几乎一样）
        run_args.log_name = f"ablation_{args.dataset}_{setting}_{ts}_{uid}.txt"

        logger.tee(
            f"\n[Run {run_id}/{len(plan)}] setting={setting} "
            f"views={run_args.views} fusion={run_args.fusion} cl={run_args.cl}(w={run_args.cl_weight})"
        )

        res = train_eval(run_args)

        rows.append(
            {
                "dataset": args.dataset,
                "setting": setting,
                "views": run_args.views,
                "fusion": run_args.fusion,
                "cl": run_args.cl,
                "cl_weight": float(run_args.cl_weight),
                "task_type": res.get("task_type", ""),
                "metric": res.get("metric", ""),
                "mean_val": res.get("mean_val", float("nan")),
                "std_val": res.get("std_val", float("nan")),
                # 兼容旧字段（若是 multilabel，这俩可能为 0）
                "mean_acc": res.get("mean_acc", float("nan")),
                "std_acc": res.get("std_acc", float("nan")),
                "log_txt_path": res.get("log_txt_path", ""),
            }
        )

        logger.tee(
            f"[Run {run_id} Done] metric={rows[-1]['metric']} "
            f"mean_val={rows[-1]['mean_val']:.4f}±{rows[-1]['std_val']:.4f} "
            f"log={rows[-1]['log_txt_path']}"
        )

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "dataset",
            "setting",
            "views",
            "fusion",
            "cl",
            "cl_weight",
            "task_type",
            "metric",
            "mean_val",
            "std_val",
            "mean_acc",
            "std_acc",
            "log_txt_path",
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    logger.tee(f"\nSaved ablation CSV to: {out_csv.resolve()}")
    logger.close()


if __name__ == "__main__":
    main()