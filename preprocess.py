# preprocess.py
import argparse
from typing import Tuple

import torch
from torch_geometric.utils import to_undirected

from utils import ensure_dir, load_dataset, set_seed, to_hg_data

_real_load = torch.load


def _load(*args, **kwargs):
    # 兼容 PyTorch 2.6+ 默认 weights_only=True 导致的 Data/pickle 加载问题
    kwargs.setdefault("weights_only", False)
    return _real_load(*args, **kwargs)


torch.load = _load


def build_ego_incidence(edge_index: torch.Tensor, num_nodes: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Ego 超边：每个节点 i 对应一个超边 e_i = {i} ∪ N(i)
    incidence: (node=j, hyperedge=i) —— 用 undirected edge 的两个方向生成
    """
    edge_index = to_undirected(edge_index, num_nodes=num_nodes)
    src = edge_index[1].contiguous()
    dst = edge_index[0].contiguous()
    self_idx = torch.arange(num_nodes, device=edge_index.device)
    src = torch.cat([src, self_idx], dim=0)
    dst = torch.cat([dst, self_idx], dim=0)
    return src.long(), dst.long()


def _infer_task_meta(data_list):
    if len(data_list) == 0:
        return {"task_type": "unknown", "num_tasks": 0, "num_classes": 0}

    y0 = data_list[0].y
    if y0 is None:
        return {"task_type": "unknown", "num_tasks": 0, "num_classes": 0}

    y0 = y0.view(-1)
    num_tasks = int(y0.numel())

    if num_tasks <= 1:
        # 单任务图分类（通常 TU）
        ys = torch.stack([d.y.view(-1)[0].to(torch.float) for d in data_list], dim=0)
        valid = torch.isfinite(ys) & (ys >= 0)
        num_classes = int(ys[valid].max().item() + 1) if bool(valid.any().item()) else 0
        return {"task_type": "multiclass", "num_tasks": 1, "num_classes": num_classes}

    # 多任务（通常 MoleculeNet/部分 OGB）
    return {"task_type": "multilabel", "num_tasks": num_tasks, "num_classes": 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="./data/TUDataset")
    parser.add_argument("--dataset", type=str, default="MUTAG")
    parser.add_argument("--out_dir", type=str, default="./hyperdata")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    # Use the official OGB name for both downloading and cache filenames.
    if args.dataset.lower().startswith(("ogbg-", "ogbg_")):
        args.dataset = args.dataset.lower().replace("_", "-")
    set_seed(args.seed)
    ensure_dir(args.out_dir)

    dataset = load_dataset(args.root, args.dataset)
    data_list = []

    for i in range(len(dataset)):
        data = dataset[i]
        data = to_hg_data(data)  # important for batching offsets

        device = data.edge_index.device
        N = int(data.num_nodes)

        # ego incidence (only)
        ego_src, ego_dst = build_ego_incidence(data.edge_index, N)
        data.inc_ego_index = torch.stack([ego_src, ego_dst], dim=0)
        data.inc_ego_w = torch.ones(ego_src.size(0), dtype=torch.float, device=device)
        data.num_hyperedges_ego = N

        data_list.append(data)

    task_meta = _infer_task_meta(data_list)

    meta = {
        "dataset": args.dataset,
        "num_graphs": len(data_list),
        # 尽量写全（对某些 dataset 可能不存在这些属性）
        "num_features": int(getattr(dataset, "num_features", 0) or 0),
        "num_classes": int(getattr(dataset, "num_classes", 0) or 0),
        "views_saved": ["ego"],  # knn 是训练时由模型动态构造，不在此落盘
        "seed": args.seed,
        # (6) 多任务/缺失标签支持：写入 task 信息（训练端也会自推断）
        "task_type": task_meta["task_type"],
        "num_tasks": task_meta["num_tasks"],
        "inferred_num_classes_from_y": task_meta["num_classes"],
    }

    out_path = f"{args.out_dir}/{args.dataset}_hyper.pt"
    torch.save({"data_list": data_list, "meta": meta}, out_path)
    print(f"Saved: {out_path}")
    print(f"Meta: {meta}")


if __name__ == "__main__":
    main()
