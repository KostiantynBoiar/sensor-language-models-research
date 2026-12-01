"""10-s windows, window labels and 100 Hz -> 30 Hz resampling for CAPTURE-24.

Window convention (CAPTURE-24 benchmark, prepare_data.py of
github.com/OxWearables/capture24, re-implemented here, not copied):

* Consecutive, non-overlapping 10-s bins by TIMESTAMP, anchored at the first
  sample of the recording (bin k covers [t0 + 10 k s, t0 + 10 (k+1) s)).
* A bin is kept only if it holds exactly 10 s * 100 Hz = 1000 samples and none
  of its x, y, z values is NaN (gaps and partial bins are dropped).
* Window label ``y`` (benchmark): the mode of the per-sample class labels of
  the annotated samples (each raw annotation mapped through the
  ``label:WillettsSpecific2018`` column; unannotated samples ignored). A window
  with no annotated sample is unlabelled (-1). The benchmark drops such windows;
  we keep them (needed for percentile fitting and contrastive training), so the
  labelled windows here are exactly the benchmark's windows.
* ``y_annomode`` (alternative, stricter): the mode of the RAW annotation with
  "unannotated" counted as a value, then mapped to a class; a window that is
  mostly unannotated is therefore unlabelled. It differs from ``y`` only in
  windows at annotation boundaries.
* ``purity``: fraction of the 1000 samples carrying the window's raw mode
  annotation ("unannotated" counted as a value), i.e. 1.0 for a window inside
  one annotation block.

Ties in a mode: an annotated value beats "unannotated"; between annotations or
classes the alphabetically first wins (as pandas' sorted ``Series.mode()``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

WINDOW_SEC = 10
FS_RAW = 100
FS_TARGET = 30
SAMPLES_RAW = WINDOW_SEC * FS_RAW            # 1000
SAMPLES_TARGET = WINDOW_SEC * FS_TARGET      # 300
WINDOW_NS = WINDOW_SEC * 1_000_000_000
RESAMPLE_UP, RESAMPLE_DOWN = 3, 10
# 'line' padding: resample_poly's default zero padding would pull the window
# edges of the ~1 g gravity offset towards 0 g (a spurious edge transient).
RESAMPLE_PADTYPE = "line"
LABEL_SCHEME = "label:WillettsSpecific2018"
UNLABELLED = -1

ACTIVITY_CLASSES: tuple[str, ...] = (
    "sleep", "sitting", "standing", "household-chores",
    "manual-work", "walking", "mixed-activity",
    "vehicle", "sports", "bicycling",
)


@dataclass
class WindowSet:
    """Windows of one recording.

    X: (n, 300, 3) float32 at 30 Hz; y, y_annomode: (n,) int8 class index in
    ACTIVITY_CLASSES order or -1; t: (n,) int64 window start (ns since epoch);
    purity: (n,) float32.
    """

    X: np.ndarray
    y: np.ndarray
    t: np.ndarray
    purity: np.ndarray
    y_annomode: np.ndarray

    def __len__(self) -> int:
        return int(self.y.shape[0])


def resample_windows(xyz_100hz: np.ndarray) -> np.ndarray:
    """Polyphase 100 -> 30 Hz resampling with scipy's anti-aliasing FIR.

    Args:
        xyz_100hz: (1000, 3) or (n, 1000, 3).

    Returns:
        (300, 3) or (n, 300, 3) float32.
    """
    xyz = np.asarray(xyz_100hz, dtype=np.float64)
    axis = xyz.ndim - 2
    out = signal.resample_poly(
        xyz, up=RESAMPLE_UP, down=RESAMPLE_DOWN, axis=axis, padtype=RESAMPLE_PADTYPE
    )
    return out.astype(np.float32)


def annotation_class_lookup(ann_dict: pd.DataFrame) -> dict[str, int]:
    """Maps raw annotation strings to class indices via the scheme column (by name).

    Args:
        ann_dict: annotation-label-dictionary.csv as a DataFrame (column
            'annotation' or index named 'annotation').

    Returns:
        {annotation: class index}; annotations whose scheme label is missing or
        not one of ACTIVITY_CLASSES are left out (they map to -1).
    """
    df = ann_dict.reset_index() if "annotation" not in ann_dict.columns else ann_dict
    lookup: dict[str, int] = {}
    for annotation, label in zip(df["annotation"], df[LABEL_SCHEME]):
        if isinstance(label, str) and label in ACTIVITY_CLASSES and annotation not in lookup:
            lookup[annotation] = ACTIVITY_CLASSES.index(label)
    return lookup


def _row_mode(codes: np.ndarray, n_values: int, nan_code: int | None) -> tuple[np.ndarray, np.ndarray]:
    """Mode of each row of non-negative integer codes.

    Ties go to the smallest code, except that nan_code (if given) loses every tie.
    Returns (mode code, count of the mode) per row; rows without any valid code
    (all < 0) get mode -1 and count 0.
    """
    n_rows, width = codes.shape
    valid = codes >= 0
    flat = (np.arange(n_rows)[:, None] * n_values + np.where(valid, codes, 0))[valid]
    counts = np.bincount(flat, minlength=n_rows * n_values).reshape(n_rows, n_values)
    score = counts.astype(np.float64)
    if nan_code is not None:
        score[:, nan_code] -= 0.5          # loses ties against annotated values
    mode = np.argmax(score, axis=1)        # argmax returns the first (smallest) on ties
    best = counts[np.arange(n_rows), mode]
    mode = np.where(best > 0, mode, -1)
    return mode, best


def make_windows(
    time_ns: np.ndarray,
    xyz: np.ndarray,
    annotation: pd.Series | np.ndarray,
    class_lookup: dict[str, int],
) -> WindowSet:
    """Cuts one recording into benchmark windows (see module docstring).

    Args:
        time_ns: (n,) int64 sample timestamps in ns.
        xyz: (n, 3) accelerometer samples in g at 100 Hz.
        annotation: (n,) raw annotation strings, NaN/None where unannotated.
        class_lookup: output of annotation_class_lookup().

    Returns:
        WindowSet sorted by window start.
    """
    time_ns = np.asarray(time_ns, dtype=np.int64)
    xyz = np.asarray(xyz, dtype=np.float64)
    cat = pd.Categorical(pd.Series(annotation, dtype="object"))
    cat = cat.reorder_categories(sorted(cat.categories))
    ann_codes = cat.codes.astype(np.int64)            # -1 = unannotated
    n_cats = len(cat.categories)

    if not np.all(np.diff(time_ns) >= 0):
        order = np.argsort(time_ns, kind="stable")
        time_ns, xyz, ann_codes = time_ns[order], xyz[order], ann_codes[order]

    empty = WindowSet(
        X=np.zeros((0, SAMPLES_TARGET, 3), np.float32), y=np.zeros(0, np.int8),
        t=np.zeros(0, np.int64), purity=np.zeros(0, np.float32), y_annomode=np.zeros(0, np.int8),
    )
    if time_ns.size == 0:
        return empty

    t0 = time_ns[0]
    wid = (time_ns - t0) // WINDOW_NS
    counts = np.bincount(wid)
    keep_row = counts[wid] == SAMPLES_RAW
    if not keep_row.any():
        return empty
    # rows are time-sorted, so the rows of each full bin are contiguous
    win_ids = wid[keep_row][::SAMPLES_RAW]
    X_raw = xyz[keep_row].reshape(-1, SAMPLES_RAW, 3)
    codes = ann_codes[keep_row].reshape(-1, SAMPLES_RAW)

    finite = ~np.isnan(X_raw).any(axis=(1, 2))
    X_raw, codes, win_ids = X_raw[finite], codes[finite], win_ids[finite]

    # benchmark label: mode of mapped per-sample classes, unannotated ignored;
    # class ties -> alphabetically first class name (pandas' sorted mode)
    code_to_class = np.full(n_cats + 1, UNLABELLED, dtype=np.int64)
    for i, name in enumerate(cat.categories):
        code_to_class[i] = class_lookup.get(name, UNLABELLED)
    sample_class = code_to_class[codes]                   # codes == -1 -> last entry (-1)
    alpha_rank = np.argsort(np.argsort(ACTIVITY_CLASSES))  # class index -> alphabetical rank
    rank_to_class = np.argsort(alpha_rank)
    ranked = np.where(sample_class >= 0, alpha_rank[np.maximum(sample_class, 0)], -1)
    mode_rank, _ = _row_mode(ranked, len(ACTIVITY_CLASSES), nan_code=None)
    y = np.where(mode_rank >= 0, rank_to_class[np.maximum(mode_rank, 0)], UNLABELLED)

    # raw-annotation mode with "unannotated" as its own value (code n_cats)
    raw = np.where(codes >= 0, codes, n_cats)
    raw_mode, raw_count = _row_mode(raw, n_cats + 1, nan_code=n_cats)
    y_annomode = np.where(raw_mode < n_cats, code_to_class[np.minimum(raw_mode, n_cats)], UNLABELLED)
    purity = raw_count / SAMPLES_RAW

    return WindowSet(
        X=resample_windows(X_raw) if len(X_raw) else empty.X,
        y=y.astype(np.int8),
        t=(t0 + win_ids * WINDOW_NS).astype(np.int64),
        purity=purity.astype(np.float32),
        y_annomode=y_annomode.astype(np.int8),
    )


TEST_PID_RANGE = (101, 151)
"""The held-out test people P101-P151 (benchmark split)."""


class TestParticipantError(ValueError):
    """Raised when a test participant's raw data is requested without include_test=True."""


def test_pid_of_path(path) -> str | None:
    """'P123' if the file name is a test participant's recording (P101-P151), else None."""
    match = re.match(r"(P\d{3})\.csv(\.gz)?$", Path(path).name)
    if match and TEST_PID_RANGE[0] <= int(match.group(1)[1:]) <= TEST_PID_RANGE[1]:
        return match.group(1)
    return None


def read_recording(path, include_test: bool = False) -> pd.DataFrame:
    """Reads one CAPTURE-24 participant file (time, x, y, z, annotation).

    Raises:
        TestParticipantError: If the file is a test participant's (P101-P151)
            and include_test is not True (pre-registration: test people are read
            only for the logged benchmark reproduction and the final test).
    """
    test_pid = test_pid_of_path(path)
    if test_pid is not None and include_test is not True:
        raise TestParticipantError(
            f"Refusing to read test participant {test_pid}; pass include_test=True explicitly."
        )
    return pd.read_csv(
        path,
        compression="gzip",
        dtype={"time": "str", "x": "float64", "y": "float64", "z": "float64", "annotation": "category"},
        engine="c",
    )


def parse_time_ns(time: pd.Series) -> np.ndarray:
    """Parses CAPTURE-24 timestamps ('2016-11-13 02:18:00.010000') to int64 ns."""
    parsed = pd.to_datetime(time, format="%Y-%m-%d %H:%M:%S.%f")
    return parsed.to_numpy().astype("datetime64[ns]").astype(np.int64)


def windows_from_dataframe(df: pd.DataFrame, class_lookup: dict[str, int]) -> WindowSet:
    """make_windows() for a DataFrame with columns time, x, y, z, annotation."""
    time_ns = parse_time_ns(df["time"])
    return make_windows(time_ns, df[["x", "y", "z"]].to_numpy(np.float64), df["annotation"], class_lookup)
