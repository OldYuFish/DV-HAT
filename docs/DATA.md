# Datasets and generated caches

## Download and preprocess

Raw datasets are loaded on demand using PyG TUDataset or OGB. Network access is
required for the first download; OGB may ask to confirm downloading. Existing
local datasets can be reused by passing their location with `--root`.

```bash
python preprocess.py --dataset MUTAG --root ./data/TUDataset
python preprocess.py --dataset PTC_MR --root ./data/TUDataset
python preprocess.py --dataset NCI1 --root ./data/TUDataset
python preprocess.py --dataset IMDB-BINARY --root ./data/TUDataset
python preprocess.py --dataset IMDB-MULTI --root ./data/TUDataset
python preprocess.py --dataset ogbg-molbace --root ./data/OGB
python preprocess.py --dataset ogbg-molbbbp --root ./data/OGB
```

The output is `hyperdata/<dataset>_hyper.pt`. OGB filenames always use the
hyphenated name, including when the input name uses underscores. Train with the
same dataset identity and the matching `--data_path`; the training runner does
not automatically preprocess or download data.

Sources: [TU datasets](https://chrsmrrs.github.io/datasets/),
[OGB graph property prediction datasets](https://ogb.stanford.edu/docs/graphprop/).
Use the dataset providers' attribution and redistribution terms.

## Why data is excluded from Git

Both `data/` (raw downloads plus PyG caches) and `hyperdata/` (derived ego hypergraph
caches) can be recreated. Keeping binary caches outside Git avoids storing a new
large binary version with every preprocessing change. `.gitignore` excludes these
directories and model checkpoint extensions.

The original local inventory is below. Sizes use MiB = 1,048,576 bytes; the data
column includes raw files, metadata, and PyG processed caches.

| Dataset | data/ total (MiB) | Hypergraph cache (MiB) |
| --- | ---: | ---: |
| MUTAG | 0.44 | 0.74 |
| PTC_MR | 0.81 | 1.33 |
| NCI1 | 25.40 | 32.56 |
| IMDB-BINARY | 7.43 | 8.51 |
| IMDB-MULTI | 7.63 | 9.23 |
| ogbg-molbace | 7.94 | 12.18 |
| ogbg-molbbbp | 7.62 | 12.08 |

Total: `data/` is **57.27 MiB**, `hyperdata/` is **76.64 MiB**, together **133.90 MiB**
(before compression, rounding the total separately). The 75 individual files and
SHA-256 hashes are recorded in `reference_data_manifest.json`; these files are
not bundled. The largest individual file is `hyperdata/NCI1_hyper.pt`, **32.56 MiB**.

GitHub's documented limits, checked on 2026-12-06, distinguish upload methods:

- Browser upload: each file must be no larger than **25 MiB**.
- Ordinary Git pushes: files above **50 MiB** trigger a warning; files above
  **100 MiB** are blocked.

Thus the current NCI1 hypergraph cache cannot be uploaded through the browser.
All current individual data files are below the ordinary Git warning and hard
limits; the aggregate 133.90 MiB is not a per-file violation. Uploading the caches
is technically possible through Git, but is not needed for this repository.
These limits are documented in [GitHub's large-file guide](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github).

If preserving the exact experimental cache bytes is important, a separately
versioned GitHub Release asset or research data archive is preferable to committing
caches in Git. Include the checksum manifest and a download link, after confirming
the dataset's redistribution terms. Git LFS is another option for data that must
be versioned with the repository, but is not required by the current individual
file sizes. No external cache archive has been created or published in this cleanup.
