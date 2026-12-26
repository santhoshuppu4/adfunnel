"""Load Criteo-format click logs and turn them into integer feature ids.

Input formats (auto-detected):
  * Kaggle Display Advertising Challenge ``train.txt``: tab-separated, no header,
    columns = label, I1..I13 (integers), C1..C26 (hashed categoricals).
  * CSV with a header row (e.g. the RecZoo ``Criteo_x4`` files): same columns,
    comma-separated, first column named ``Label``/``label``.

Design choices
  * Rows are read in chunks and converted to integer ids immediately, so a few
    million rows fit in a laptop's memory (int32 ids, not Python strings).
  * Integer features use the classic Criteo transform: v > 2 -> floor(log(v)^2),
    so heavy-tailed counts become a small number of buckets, treated as tokens.
  * Every field gets its own id range. Tokens seen fewer than ``min_count``
    times in the *training* split share one out-of-vocabulary id per field,
    which keeps the embedding table small and gives unseen values a home.
  * With one file, splits follow file order (the Kaggle file is in time order):
    train on the past, validate and test on the future. With separate
    train/validation/test files (e.g. RecZoo Criteo_x4, a random 8:1:1 split),
    those files are used as given and results are labeled as a random split.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

INT_COLS = [f"I{i}" for i in range(1, 14)]
CAT_COLS = [f"C{i}" for i in range(1, 27)]
FEATURE_COLS = INT_COLS + CAT_COLS
N_FIELDS = len(FEATURE_COLS)  # 39
MISSING_INT = -999  # token for an empty integer field


def transform_int(values: np.ndarray) -> np.ndarray:
    """Criteo integer transform. NaN -> MISSING_INT, v > 2 -> floor(log(v)^2), else v."""
    v = np.asarray(values, dtype=np.float64)
    out = np.full(v.shape, MISSING_INT, dtype=np.int64)
    ok = ~np.isnan(v)
    big = ok & (v > 2)
    small = ok & ~big
    out[big] = np.floor(np.log(v[big]) ** 2).astype(np.int64)
    out[small] = v[small].astype(np.int64)
    return out


def _hash_strings(values: pd.Series) -> np.ndarray:
    """Deterministic 64-bit hash of string tokens (pandas' fixed-key SipHash)."""
    s = values.fillna("").astype(str).to_numpy(dtype=object)
    return pd.util.hash_array(s, categorize=True).astype(np.uint64)


def detect_format(path: str | Path) -> str:
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        first = fh.readline()
    if first.lower().startswith("label"):
        return "csv"
    if "\t" in first:
        return "kaggle"
    return "csv-noheader"


def read_raw_keys(path: str | Path, max_rows: int | None = None, chunksize: int = 200_000):
    """Return (labels int8 [N], keys uint64 [N, 39]) without holding strings for all rows."""
    fmt = detect_format(path)
    names = ["label"] + FEATURE_COLS
    kwargs = dict(chunksize=chunksize, nrows=max_rows, dtype={c: str for c in CAT_COLS})
    if fmt == "kaggle":
        reader = pd.read_csv(path, sep="\t", header=None, names=names, **kwargs)
    elif fmt == "csv":
        reader = pd.read_csv(path, sep=",", header=0, **kwargs)
    else:
        reader = pd.read_csv(path, sep=",", header=None, names=names, **kwargs)

    labels, keys = [], []
    for chunk in reader:
        chunk.columns = ["label"] + FEATURE_COLS  # normalise header spelling
        k = np.empty((len(chunk), N_FIELDS), dtype=np.uint64)
        for j, c in enumerate(INT_COLS):
            k[:, j] = transform_int(pd.to_numeric(chunk[c], errors="coerce").to_numpy()).astype(np.int64).view(np.uint64)
        for j, c in enumerate(CAT_COLS, start=len(INT_COLS)):
            k[:, j] = _hash_strings(chunk[c])
        labels.append(chunk["label"].to_numpy(dtype=np.int8))
        keys.append(k)
    if not labels:
        raise ValueError(f"no rows read from {path}")
    return np.concatenate(labels), np.concatenate(keys)


@dataclass
class Vocab:
    """Per-field sorted arrays of kept raw keys plus each field's id offset.

    Field j owns ids [offset_j, offset_j + 1 + len(kept_j)). offset_j itself is
    that field's out-of-vocabulary id.
    """

    kept: list[np.ndarray]
    offsets: np.ndarray
    min_count: int
    size: int = field(init=False)

    def __post_init__(self):
        self.size = int(self.offsets[-1] + 1 + len(self.kept[-1]))

    @classmethod
    def fit(cls, keys: np.ndarray, min_count: int) -> "Vocab":
        kept, offsets, nxt = [], [], 0
        for j in range(keys.shape[1]):
            uniq, counts = np.unique(keys[:, j], return_counts=True)
            k = uniq[counts >= min_count]  # np.unique returns sorted keys
            kept.append(k)
            offsets.append(nxt)
            nxt += 1 + len(k)
        return cls(kept=kept, offsets=np.asarray(offsets, dtype=np.int64), min_count=min_count)

    def transform(self, keys: np.ndarray) -> np.ndarray:
        ids = np.empty(keys.shape, dtype=np.int64)
        for j in range(keys.shape[1]):
            k = self.kept[j]
            if len(k) == 0:
                ids[:, j] = self.offsets[j]
                continue
            pos = np.minimum(np.searchsorted(k, keys[:, j]), len(k) - 1)
            found = k[pos] == keys[:, j]
            ids[:, j] = np.where(found, self.offsets[j] + 1 + pos, self.offsets[j])
        return ids

    def save(self, path: str | Path):
        arrays = {f"kept_{j}": k for j, k in enumerate(self.kept)}
        np.savez_compressed(path, offsets=self.offsets, min_count=self.min_count, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "Vocab":
        z = np.load(path)
        kept = [z[f"kept_{j}"] for j in range(len(z["offsets"]))]
        return cls(kept=kept, offsets=z["offsets"], min_count=int(z["min_count"]))


@dataclass
class Splits:
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    vocab: Vocab


def time_split(n: int, val_frac: float, test_frac: float) -> tuple[slice, slice, slice]:
    n_test = int(round(n * test_frac))
    n_val = int(round(n * val_frac))
    n_train = n - n_val - n_test
    if n_train <= 0 or n_val <= 0 or n_test <= 0:
        raise ValueError("not enough rows for a train/val/test split")
    return slice(0, n_train), slice(n_train, n_train + n_val), slice(n_train + n_val, n)


def build_splits(path: str | Path, max_rows: int | None = None, min_count: int = 10,
                 val_frac: float = 0.1, test_frac: float = 0.1) -> Splits:
    y, keys = read_raw_keys(path, max_rows=max_rows)
    tr, va, te = time_split(len(y), val_frac, test_frac)
    vocab = Vocab.fit(keys[tr], min_count=min_count)  # vocabulary from the past only
    ids = vocab.transform(keys)
    return Splits(ids[tr], y[tr], ids[va], y[va], ids[te], y[te], vocab)


def build_splits_from_files(train_path: str | Path, val_path: str | Path, test_path: str | Path,
                            max_rows: int | None = None, val_rows: int | None = None, test_rows: int | None = None,
                            min_count: int = 10) -> Splits:
    """Use a dataset's own train/validation/test files (e.g. the RecZoo Criteo_x4 benchmark split).

    The vocabulary is still fit on the training file only.
    """
    y_tr, k_tr = read_raw_keys(train_path, max_rows=max_rows)
    y_va, k_va = read_raw_keys(val_path, max_rows=val_rows)
    y_te, k_te = read_raw_keys(test_path, max_rows=test_rows)
    vocab = Vocab.fit(k_tr, min_count=min_count)
    return Splits(vocab.transform(k_tr), y_tr, vocab.transform(k_va), y_va, vocab.transform(k_te), y_te, vocab)


def negative_downsample(x: np.ndarray, y: np.ndarray, keep_rate: float, seed: int = 0):
    """Keep all positives and a ``keep_rate`` fraction of negatives (train split only)."""
    if not 0 < keep_rate <= 1:
        raise ValueError("keep_rate must be in (0, 1]")
    if keep_rate == 1:
        return x, y
    rng = np.random.default_rng(seed)
    mask = (y == 1) | (rng.random(len(y)) < keep_rate)
    return x[mask], y[mask]


def save_meta(path: str | Path, **meta):
    Path(path).write_text(json.dumps(meta, indent=2))
