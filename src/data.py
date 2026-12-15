"""Loading CIC-IDS2017 (MachineLearningCSV) and the stateless cleaning steps.

Everything in this file is either a pure function of one row or a schema-level
operation, so it can run before the split. Steps that learn from the data
(imputation, scaling, removal of constant features) live in preprocess.py and
are fitted on the training split only.
"""
import hashlib
import zipfile

import numpy as np
import pandas as pd

from . import config as C


# --------------------------------------------------------------------- archive
def md5_of(path, block=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def check_archive(zip_path=C.RAW_ZIP, md5_path=C.RAW_MD5):
    """Compare the MD5 of the archive with the value published next to it."""
    expected = md5_path.read_text().split()[0].strip().lower()
    actual = md5_of(zip_path)
    return {"archive": zip_path.name, "expected": expected, "actual": actual,
            "match": expected == actual, "size_MB": round(zip_path.stat().st_size / 2**20, 1)}


def extract_archive(zip_path=C.RAW_ZIP, raw_dir=C.RAW_DIR):
    """Unzip the eight CSV files once; later calls only locate them."""
    wanted = {name for name, _ in C.FILES}
    found = {p.name: p for p in raw_dir.rglob("*.csv") if p.name in wanted}
    if len(found) < len(wanted):
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(raw_dir)
        found = {p.name: p for p in raw_dir.rglob("*.csv") if p.name in wanted}
    missing = wanted - set(found)
    if missing:
        raise FileNotFoundError(f"CSV files not found in the archive: {sorted(missing)}")
    return {day: found[name] for name, day in C.FILES}


# --------------------------------------------------------------------- loading
def read_day(path, day):
    """Read one capture session. Numeric columns as float32, Label as category."""
    header = pd.read_csv(path, nrows=0, encoding="utf-8").columns
    dtype = {c: np.float32 for c in header if c.strip() != C.LABEL}
    dtype.update({c: "category" for c in header if c.strip() == C.LABEL})
    df = pd.read_csv(path, dtype=dtype, encoding="utf-8")
    df.columns = [c.strip() for c in df.columns]
    df["day"] = day
    df["row_in_file"] = np.arange(len(df), dtype=np.int32)
    return df


def load_raw(refresh=False, verbose=True):
    """All eight files concatenated, with `day` and `row_in_file` kept.

    Reads the CSV files (refresh=True, or when there is no cache yet) and caches
    them as one Parquet file in data/interim with float32 kept; otherwise reads the cache.
    """
    cache = C.INTERIM_DIR / "raw.parquet"
    if not refresh and cache.exists():
        df = pd.read_parquet(cache)
    else:
        paths = extract_archive()
        parts = []
        for day, path in paths.items():
            part = read_day(path, day)
            if verbose:
                print(f"{day:16s} {path.name:62s} {len(part):>9,d} rows")
            parts.append(part)
        labels = sorted(set().union(*[p[C.LABEL].cat.categories for p in parts]))
        for p in parts:
            p[C.LABEL] = p[C.LABEL].cat.set_categories(labels)
        df = pd.concat(parts, ignore_index=True)
        del parts
        df.to_parquet(cache, index=False)
    df["day"] = pd.Categorical(df["day"], categories=C.DAYS, ordered=True)
    return df


def feature_columns(df):
    return [c for c in df.columns if c not in C.META and not c.startswith("meta_")]


# --------------------------------------------------------------------- hashing
def hash_rows(df, cols, chunk=250_000):
    """64-bit hash of every row over `cols` (pd.util.hash_pandas_object, index=False).

    Done in chunks so that only a slice of the frame is copied at a time. The
    hash of a row does not depend on the other rows, so chunking changes nothing.
    """
    out = np.empty(len(df), dtype=np.uint64)
    for start in range(0, len(df), chunk):
        part = df.iloc[start:start + chunk][cols]
        out[start:start + chunk] = pd.util.hash_pandas_object(part, index=False).to_numpy()
    return out


def column_signature(values):
    return hashlib.sha1(np.ascontiguousarray(values).tobytes()).hexdigest()


def identical_column_groups(df, cols, skip_constant=True):
    """Groups of columns whose values are identical on every row (NaN == NaN).

    Constant columns are skipped: they are all 'identical' to each other, and
    removing them is a learned step (VarianceThreshold fitted on train).
    """
    if skip_constant:
        const = set(constant_columns(df, cols))
        cols = [c for c in cols if c not in const]
    by_sig = {}
    for c in cols:
        by_sig.setdefault(column_signature(df[c].to_numpy()), []).append(c)
    groups = []
    for members in by_sig.values():
        if len(members) > 1:
            first = df[members[0]].to_numpy()
            same = [m for m in members if np.array_equal(first, df[m].to_numpy(), equal_nan=True)]
            if len(same) > 1:
                groups.append(same)
    return groups


def constant_columns(df, cols):
    return [c for c in cols if df[c].nunique(dropna=False) == 1]


# --------------------------------------------------------------- cleaning steps
WIN_COLS = ["Init_Win_bytes_forward", "Init_Win_bytes_backward"]


def repair_label(text):
    """'Web Attack � Brute Force' -> 'Web Attack - Brute Force'."""
    fixed = "".join(ch if ord(ch) < 128 else "-" for ch in str(text))
    return " ".join(fixed.split())


def repair_labels(df):
    old = list(df[C.LABEL].cat.categories)
    new = [repair_label(c) for c in old]
    df[C.LABEL] = df[C.LABEL].cat.rename_categories(dict(zip(old, new)))
    return {o: n for o, n in zip(old, new) if o != n}


def fix_values(df, feat_cols):
    """Stateless value repairs, applied row by row.

    1. +/-Infinity -> NaN (a rate divided by a zero duration is undefined; the
       median imputer fitted on train fills it later, with an indicator column).
    2. A 0/1 flag for Init_Win_bytes_* == -1, which marks 'no window observed'.
    3. Every other negative value is impossible for a count, length, time or
       rate, so it is clipped at 0. log1p in the pipeline also needs x >= 0.
    Returns the number of values changed per step.
    """
    log = {"inf_to_nan": 0, "negative_clipped": 0}
    for c in WIN_COLS:
        df[f"{c}_is_-1"] = (df[c] == -1).astype(np.float32)
    for c in feat_cols:
        v = df[c].to_numpy(copy=True)
        inf = np.isinf(v)
        neg = (v < 0) & ~inf
        if inf.any() or neg.any():
            log["inf_to_nan"] += int(inf.sum())
            log["negative_clipped"] += int(neg.sum())
            v[inf] = np.nan
            v[neg] = 0.0
            df[c] = v
    return log


def label_to_binary(labels):
    return (np.asarray(labels) != "BENIGN").astype(np.int8)


# ------------------------------------------------------- rebuild from manifest
def clean_columns_and_values(df, drop_cols):
    """Task 2 steps 1 and 3 in the order the notebook runs them.

    Destination Port is kept as `meta_dst_port` (not a feature) for error analysis.
    """
    df["meta_dst_port"] = df[C.PORT]
    df = df.drop(columns=list(drop_cols))
    repair_labels(df)
    fix_values(df, feature_columns(df))
    return df


def rebuild_splits(manifest_path=None, spec_path=None):
    """Rebuild the cleaned train/val/test rows from the raw CSVs and the manifest.

    The manifest stores (day, row_in_file, split) for every row that survived
    deduplication; the spec stores the dropped columns. Nothing else is needed.
    """
    import json
    manifest_path = manifest_path or C.MANIFEST_DIR / "split_manifest.parquet"
    spec_path = spec_path or C.MANIFEST_DIR / "split_manifest.json"
    spec = json.loads(spec_path.read_text())
    df = load_raw()
    df = clean_columns_and_values(df, spec["dropped_columns"])
    man = pd.read_parquet(manifest_path)
    man["day"] = pd.Categorical(man["day"].astype(str), categories=C.DAYS, ordered=True)
    df = df.merge(man, on=["day", "row_in_file"], how="inner", validate="one_to_one")
    return df
