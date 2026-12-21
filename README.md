# DLC Assignment 1: leakage-free data preparation and an MLP intrusion detector (CIC-IDS2017)

Deep Learning in Cybersecurity, Astana IT University.
Team: Sagidulla Ayan (Tasks 1–2), Nurbek Adilbekov (Tasks 3–4), Aldiyar Kaliev (Tasks 5–6).

Binary task: BENIGN = 0, every attack label = 1. The original label is kept for per-attack analysis.
The report (PDF) is submitted in Moodle; this repository holds the code, the executed notebooks,
the split manifest and the result tables.

## 1. Data

The dataset is **not** in this repository. Download `MachineLearningCSV.zip` and
`MachineLearningCSV.md5` from the official CIC-IDS2017 page
(https://www.unb.ca/cic/datasets/ids-2017.html, "Download this dataset", folder `CIC-IDS-2017/CSVs`)
and put both files into `data/`:

```
data/MachineLearningCSV.zip     235,102,953 bytes
data/MachineLearningCSV.md5     4f83860afbf29cac8163854095bf6cf7
```

If the official server is slow, the same file is mirrored on Hugging Face
(`bencorn/CICIDS2017`, `csvs/MachineLearningCSV.zip`); it has the same MD5, so the bytes are identical
(we ran the notebooks on this copy, then downloaded the archive from the official page as well: all eight
CSV files are byte-identical, same MD5 per file). Notebook 01 checks the MD5 and unzips the eight CSV files into `data/raw/`. To keep the data
somewhere else, set `DLC_DATA_DIR=/path/to/folder` before starting Jupyter.
We used the full archive (2,830,743 flows); no rows were sampled away.

## 2. Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt      # pinned versions, Python 3.13
```

On Windows, activate the environment with `.venv\Scripts\activate` and run the notebooks one by one
in Jupyter or with the `nbconvert` command below (`run_all.sh` is a bash script).

## 3. Run order

The notebooks must run in this order, each top to bottom (later ones read files written by earlier ones):

| # | Notebook | Task | Writes | Time on our laptop |
|---|----------|------|--------|--------------------|
| 1 | `notebooks/01_data_audit.ipynb` | Task 1 audit | `data/interim/raw.parquet`, `results/audit.json`, audit tables | 23 s |
| 2 | `notebooks/02_cleaning_splits.ipynb` | Task 2 cleaning, splits | `data/processed/*`, `manifests/split_manifest.*`, `models/preprocess.joblib` | 31 s |
| 3 | `notebooks/03_baselines.ipynb` | Task 3 baselines | `models/LogReg.joblib`, `models/HGB.joblib`, `results/baselines.json` | 3 min |
| 4 | `notebooks/04_mlp.ipynb` | Task 4 MLP | `models/mlp_seed*.pt`, `results/mlp.json` | 25 min |
| 5 | `notebooks/05_evaluation.ipynb` | Task 5 test evaluation | `results/evaluation.json`, `results/tables/t5_*` | 9 s |
| 6 | `notebooks/06_leakage_experiment.ipynb` | Task 6 leakage | `results/leakage.json`, `results/tables/t6_*` | 3.5 min |

From the command line:

```bash
./run_all.sh            # runs the six notebooks in order with nbconvert --execute --inplace
```

or one notebook at a time:

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/01_data_audit.ipynb
```

The test split is loaded only in notebook 05, in one cell, after every model and every threshold is fixed.

## 4. Seeds and hardware

* `SEED = 42` for the split, the tuning subsample, scikit-learn models and NumPy.
* MLP final configuration: seeds 42, 43, 44 (`torch.manual_seed`, `torch.use_deterministic_algorithms(True)`).
* Seeds live in `src/config.py`; `src/utils.set_seeds` sets Python, NumPy and PyTorch together.
* Hardware: MacBook with Apple M2 (8 cores), 8 GB RAM, macOS 15, CPU only (PyTorch uses 4 threads).
  Peak memory of any notebook stayed below 3.8 GB because all numeric columns are read as float32.
  The whole run (`./run_all.sh`) took about 33 minutes; most of it is the MLP search and the three seeds.

## 5. Split manifest

`manifests/split_manifest.parquet` stores `(day, row_in_file, split)` for each of the 2,199,160 rows that
survive cleaning; `manifests/split_manifest.json` stores the dropped columns, the feature list, the row
counts and a SHA-256 of the sorted feature-vector hashes of every split. `src.data.rebuild_splits()`
rebuilds the three splits from the raw CSV files and the manifest; the last cell of notebook 02 checks
that the checksums match.

## 6. Repository layout

```
src/            config (paths, seeds), data loading + stateless cleaning, preprocessing pipeline,
                MLP class, metrics and threshold rule
notebooks/      01–06, executed, with outputs
manifests/      split manifest
results/        tables (CSV), figures (PNG), summary JSON files
requirements.txt, run_all.sh
```

`data/` and `models/` are created by the notebooks and are not committed.
