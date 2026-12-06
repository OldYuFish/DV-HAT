# Reproducibility notes

## What this release preserves

The model architecture, loss functions, training defaults, split logic, and seven
baseline model implementations are preserved from the supplied source files.
Only the following functional packaging fixes were applied:

1. `model_DV-HAT.py` is distributed as `model.py`, matching the existing imports
   in the training and cost profiling scripts. Its contents are unchanged.
2. `utils.load_dataset` accepts either hyphens or underscores in OGB names.
   Preprocessing normalizes OGB output filenames to the official hyphenated form.
3. `main.py` resolves either OGB spelling to the existing dataset-specific kNN
   table. Previously a hyphenated OGB name silently fell back to the generic k.
4. The baseline CLI parses `--heal_beta` as a float instead of an integer, so
   explicit values such as `--heal_beta 0.01` work. Its default is unchanged.
5. `baselines/__init__.py` makes the baseline package explicit.
6. A HEAL encoder docstring uses a raw string to avoid an invalid escape-sequence
   warning. Its text and executable model logic are unchanged.

## Protocol

- `utils.make_splits` performs repeated stratified holdouts for multiclass labels.
  Each repeat uses a split RNG seed of `seed + 1000 + repeat_index`.
- `folds` is a repeat count, not disjoint K-fold cross-validation.
- Best epochs are selected on the validation set, and the same set provides the
  reported score. There is no held-out test estimate in `main.py`.
- The seven supplied datasets are treated as graph classification. For the two
  single-task OGB datasets, this runner reports accuracy and does not call OGB's
  evaluator or use its scaffold split.
- kNN uses `int(k_weight * dataset_base_k)`. The base values for MUTAG, PTC_MR,
  NCI1, IMDB-BINARY, IMDB-MULTI, ogbg-molbbbp, and ogbg-molbace are respectively
  20, 14, 32, 96, 66, 26, and 37. Default `k_weight` is 0.6.
- The default `knn_mode=static` constructs kNN once per forward pass from the
  current embedded features and reuses it across layers; it is not a permanently
  fixed graph saved by preprocessing. `layer` rebuilds kNN per layer.
- Preprocessing saves ego incidences, not kNN incidences. `HGData.__inc__` handles
  both node and hyperedge offsets when multiple graphs are batched.

## Limits of the available reproduction record

The workspace has no original dependency lockfile or verified paper-specific
configuration table. Local logs contain multiple settings: NCI1 and molbbbp have
500-epoch runs, several TU runs use a batch size of 64, and IMDB logs include
both contrastive and zero-contrastive runs. Older MUTAG / IMDB-BINARY logs record
an explicit `k` option, while the current CLI exposes `k_weight`. Therefore the
README examples must not be interpreted as a guarantee of reproducing a paper
table. Match parameters to the final paper and retain the corresponding configs
when reporting reproduction results.

The baseline runner has separate split and feature preprocessing code. Its use of
the same seed alone does not prove identical folds or features. HEAL's label rate
also changes the amount of supervised data. These behaviors have not been changed
as part of packaging.

Original `.pt` caches can be identified using `reference_data_manifest.json`.
Rebuilding with a different PyTorch/PyG version can change serialized bytes even
when the graph content is equivalent. The loaders use Python pickle through
`torch.load`; load only data generated locally or obtained from a trusted source.

## Validation scope

Release preparation checks Python syntax, local import targets, CLI argument
definitions, dataset alias handling, copied-source integrity, and excluded files.
On 2026-12-06, a CPU smoke run also passed using Python 3.11.15, PyTorch
2.11.0+cu128 (CUDA disabled), PyG 2.8.1, torch-scatter 2.1.2+pt211cpu,
NumPy 2.4.3, and OGB 1.3.6. PyTorch was reused from an existing local environment;
the missing dependencies were installed in a temporary virtual environment.

The run regenerated MUTAG's processed data and ego incidences from the existing
local raw files: 188 graphs, 7 node features, and 2 classes. It did not test a
fresh dataset download. The following training command completed with exit code 0:

```bash
python main.py --dataset MUTAG --data_path ./hyperdata/MUTAG_hyper.pt --folds 1 --epochs 1 --hidden_dim 16 --layers 1 --heads 4 --batch_size 32 --log_name mutag_smoke_test.txt
```

The run used seed 42, 151 training graphs and 37 validation graphs, ego/kNN views,
gated fusion, and contrastive learning with weight 0.3. It exercised preprocessing,
model import, graph batching, forward/backward computation, optimizer updates,
best-state restoration, and validation. Training loss was 1.722001 (supervised:
0.726301; unweighted contrastive: 3.319001), validation loss was 0.699214, and
validation accuracy was 13/37 = 0.351351. All logged losses were finite.

This is an execution check, not a reproduction of paper performance or a GPU /
all-dataset / baseline training validation. The temporary environment, installation
downloads, datasets, hypergraph cache, and run log were removed afterward; only
this validation record remains. The source code needed no changes for this run.
