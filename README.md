# DV-HAT

Research code for DV-HAT, published at **KSEM 2026**.

The model combines ego and kNN hypergraph views, two-step hypergraph attention,
view fusion, and multi-view graph contrastive learning for graph classification.

## Repository contents

| File / directory | Purpose |
| --- | --- |
| `model.py` | DV-HAT model and hypergraph attention components |
| `main.py` | Training and repeated validation |
| `preprocess.py` | Dataset loading and ego hypergraph construction |
| `utils.py` | Dataset adapters, batching, seeds, and splits |
| `ablation.py` | Experiments without kNN, gating, or contrastive loss |
| `baseline.py`, `baselines/` | Seven baseline implementations and their runner |
| `bench_nci1_cost.py` | Parameter counts, timing, and FLOP profiling |
| `docs/DATA.md` | Dataset preparation and storage policy |
| `docs/REPRODUCIBILITY.md` | Evaluation protocol and release changes |
| `docs/reference_data_manifest.json` | Sizes and SHA-256 hashes of the original local data files |

Datasets, caches, logs, checkpoints, IDE files, and Python bytecode are excluded.
Run the commands below from this repository's root.

## Installation

Use a dedicated Python environment. The original experiment environment was not
recorded in the supplied files; `requirements.txt` is not an exact environment lock.
The following Python 3.11 / PyTorch 2.6 CPU setup is a starting configuration,
not a claim that the original experiments used these versions:

```bash
conda create -n dvhat python=3.11 -y
conda activate dvhat
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install torch-scatter --only-binary=:all: -f https://data.pyg.org/whl/torch-2.6.0+cpu.html
python -m pip install -r requirements.txt
```

For GPU training, install a CUDA-enabled PyTorch build and the corresponding
`torch-scatter` wheel. Follow the [PyTorch installation selector](https://pytorch.org/get-started/locally/)
and [PyG wheel compatibility instructions](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).
`torch-scatter` is required by this code. `torch-cluster` is optional: HG-GIN has
a PyTorch kNN fallback. Additional MoleculeNet datasets can require RDKit; the
seven datasets listed below use TU or OGB loaders.

Check the environment before a long run:

```bash
python -c "import torch, torch_geometric, torch_scatter, ogb, numpy, tqdm; print(torch.__version__, torch_geometric.__version__, torch.cuda.is_available())"
python main.py --help
python preprocess.py --help
python baseline.py --help
```

## Quick start

The first preprocessing call downloads MUTAG through PyG if it is not cached:

```bash
python preprocess.py --dataset MUTAG --root ./data/TUDataset
python main.py --dataset MUTAG --data_path ./hyperdata/MUTAG_hyper.pt
```

A short end-to-end execution check (not a paper reproduction):

```bash
python main.py --dataset MUTAG --data_path ./hyperdata/MUTAG_hyper.pt --folds 1 --epochs 1 --hidden_dim 16 --layers 1 --heads 4 --batch_size 32
```

`main.py` selects CUDA when available and otherwise uses CPU. Training logs are
written under `results/`. The best weights are retained in memory during each
repeat; this runner does not export a model checkpoint.

The supplied dataset set is MUTAG, PTC_MR, NCI1, IMDB-BINARY, IMDB-MULTI,
ogbg-molbace, and ogbg-molbbbp. See [dataset commands](docs/DATA.md) for all seven.

For OGB, both `ogbg-molbace` and `ogbg_molbace` are accepted. Preprocessing always
writes the canonical filename with a hyphen:

```bash
python preprocess.py --dataset ogbg-molbace --root ./data/OGB
python main.py --dataset ogbg-molbace --data_path ./hyperdata/ogbg-molbace_hyper.pt
```

## Ablations and baselines

```bash
python ablation.py --dataset MUTAG --data_path ./hyperdata/MUTAG_hyper.pt --include_full
python baseline.py --dataset MUTAG --root ./data/TUDataset --baselines gcn --out_csv ./results/gcn_MUTAG.csv
python bench_nci1_cost.py --dataset NCI1 --root ./data/TUDataset --device cpu
```

Baseline choices are `hg_gin`, `gat`, `gcn`, `hypergcn`, `dgcnn`, `g_tuning`, and
`heal`. These are the implementations supplied with this project; they have not
been verified as upstream authors' official implementations. See
[baseline notes](baselines/README.md) for adaptations and provenance limitations.
The ablation runner inherits training defaults from `main.py`; it does not expose
every training option. Inspect `--help` before running long experiments.

## Evaluation and reproduction

The default `--folds 10` means **10 repeated train/validation holdouts**, with
`--val_ratio 0.2`; it is not conventional disjoint 10-fold cross-validation.
The runner selects the best validation epoch and reports the mean and population
standard deviation of those validation scores. There is **no independent test
set** in this runner. OGB experiments use this local protocol rather than the
official scaffold split / ROC-AUC benchmark protocol.

Defaults are examples, not verified dataset-specific settings for every paper
table. Existing local logs include different batch sizes, epochs, and contrastive
settings. See [reproducibility details](docs/REPRODUCIBILITY.md).

## Paper and licensing metadata

The supplied workspace does not include the paper's complete title, author list,
DOI, BibTeX record, or a license file. Add the verified publication citation and
the rights holder's chosen license when publishing. No license or third-party
copyright ownership is inferred by this code cleanup.
