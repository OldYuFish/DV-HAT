# Baselines

These source files are included to make the project's comparisons inspectable
and runnable. They are not required to train DV-HAT itself, but `baseline.py` and
`bench_nci1_cost.py` import them. Removing this directory would break those runners.

| CLI name | Implementation | Entry class |
| --- | --- | --- |
| `gcn` | `gcn.py` | `GCNNet` |
| `gat` | `gat.py` | `GATNet` |
| `dgcnn` | `dgcnn.py` | `DGCNNNet` |
| `hypergcn` | `hypergcn.py` | `HyperGCNNet` |
| `hg_gin` | `hg_gin.py` | `HGGinNet` |
| `g_tuning` | `fine_tuning.py` | `GTuningNet` |
| `heal` | `heal.py` | `HEALNet` |

Run from the repository root, for example:

```bash
python baseline.py --dataset MUTAG --root ./data/TUDataset --baselines gcn
python baseline.py --dataset ogbg-molbace --root ./data/OGB --baselines hypergcn
```

Use `--use_node_attr` and `--x_mode` deliberately when comparing feature settings.
The baseline and DV-HAT runners do not automatically enforce identical feature
construction or split indices. HEAL uses a labeled subset and an unlabeled subset
within the training partition; its default label rate is 0.1. HyperGCN is adapted
to graph classification with ego hyperedges when incidence is absent. The supplied
G-TUNING implementation can run without pretrained weights. These choices matter
when interpreting comparisons with published baseline results.

No upstream URLs, license notices, or authorship metadata were found in the supplied
baseline files. Their provenance has not been established by this cleanup. Do not
describe them as official upstream implementations. If any code was copied or
adapted from external repositories, retain the applicable original notices and
record its source and license before public redistribution.
