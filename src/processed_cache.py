"""Per-participant cache of preprocessed windows (written by scripts/preprocess.py).

Layout::

    data/processed/<PID>/X.npy          (n, 300, 3) float32, 30 Hz, g
    data/processed/<PID>/y.npy          (n,) int8 class index (ACTIVITY_CLASSES order), -1 unlabelled
    data/processed/<PID>/y_annomode.npy (n,) int8 NaN-counting raw-annotation mode label
    data/processed/<PID>/t.npy          (n,) int64 window start, ns since epoch
    data/processed/<PID>/purity.npy     (n,) float32 fraction of samples with the mode annotation
    data/processed/<PID>/y_walmsley.npy (n,) int8 intensity class (Walmsley2020, INTENSITY_CLASSES order), -1 unlabelled
    data/processed/<PID>/meta.json      counts + params hash
    data/processed/<PID>/features.npy   (n, 37) float32 caption features (written by scripts/fit_percentiles.py)
    data/processed/manifest.json        all PIDs + parameters + params hash + git commit

Everything downstream reads windows through load_processed() (memory-mapped).
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np

try:
    import windowing as W
except ImportError:
    from src import windowing as W

DEFAULT_PROCESSED_DIR = Path("data/processed")
WINDOW_FILES = ("X", "y", "y_annomode", "t", "purity", "y_walmsley")
MANIFEST_NAME = "manifest.json"
TEST_PID_RANGE = W.TEST_PID_RANGE

def source_sha256(path: str | Path) -> str:
    """SHA-256 of a source file's bytes (part of the parameter hashes, so that any
    code change invalidates the caches and percentiles built with the old code)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


WINDOWING_SOURCE_SHA256 = source_sha256(W.__file__)

PREPROCESS_PARAMS: dict = {
    "version": 2,
    "windowing_source_sha256": WINDOWING_SOURCE_SHA256,
    "window_sec": W.WINDOW_SEC,
    "fs_raw": W.FS_RAW,
    "fs_target": W.FS_TARGET,
    "window_rule": "non-overlapping timestamp bins from the first sample; exactly 1000 samples; no NaN in x,y,z",
    "resample": f"scipy.signal.resample_poly(up={W.RESAMPLE_UP}, down={W.RESAMPLE_DOWN}, padtype='{W.RESAMPLE_PADTYPE}')",
    "label_scheme": W.LABEL_SCHEME,
    "label_rule": "benchmark: mode of mapped per-sample classes over annotated samples; -1 if none",
    "label_rule_annomode": "mode of raw annotation counting unannotated as a value, then mapped",
    "tie_rule": "annotated beats unannotated; otherwise alphabetically first",
    "classes": list(W.ACTIVITY_CLASSES),
    "intensity_scheme": W.INTENSITY_SCHEME,
    "intensity_classes": list(W.INTENSITY_CLASSES),
    "intensity_rule": "same as label_rule, on the intensity scheme",
}


def params_hash(params: dict = PREPROCESS_PARAMS) -> str:
    """Short SHA-256 of the canonical JSON of the preprocessing parameters
    (which include the SHA-256 of windowing.py's source)."""
    blob = json.dumps(params, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def pid_number(pid: str) -> int:
    match = re.fullmatch(r"P(\d{3})", pid)
    if not match:
        raise ValueError(f"Not a participant ID: {pid!r}")
    return int(match.group(1))


def is_test_pid(pid: str) -> bool:
    """True for the held-out test people P101-P151."""
    low, high = TEST_PID_RANGE
    return low <= pid_number(pid) <= high


def refuse_test_pid(pid: str, include_test: bool = False) -> None:
    """Raises W.TestParticipantError for a test person (P101-P151, any case)
    unless include_test is True. Other strings pass (they are not test people)."""
    match = re.fullmatch(r"[Pp](\d{3})", str(pid))
    if match and TEST_PID_RANGE[0] <= int(match.group(1)) <= TEST_PID_RANGE[1] and include_test is not True:
        raise W.TestParticipantError(
            f"Refusing to load test participant {pid}; pass include_test=True explicitly."
        )


DEV_PIDS = [f"P{i:03d}" for i in range(1, 101)]
"""The development people P001-P100 (training and validation)."""


def check_pids(pids: list[str], include_test: bool) -> list[str]:
    """Validates participant IDs and refuses test people unless include_test.

    Returns:
        The sorted, de-duplicated IDs.

    Raises:
        ValueError: For a string that is not a participant ID.
        W.TestParticipantError: For a test person without include_test.
    """
    for pid in pids:
        pid_number(pid)
    test = [pid for pid in pids if is_test_pid(pid)]
    if test and not include_test:
        raise W.TestParticipantError(
            f"Refusing to read test participants {test}; pass --include-test explicitly."
        )
    return sorted(set(pids))


def git_commit(repo_dir: Path | None = None) -> str | None:
    """HEAD commit (with '-dirty' if tracked files are modified), or None.

    A bare commit stamp cannot show that the tree was clean (untracked files
    are ignored here); results record git_state() next to it."""
    cwd = repo_dir or Path(__file__).resolve().parents[1]
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=cwd, capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return head + ("-dirty" if dirty else "")


def git_state(repo_dir: Path | None = None) -> dict:
    """HEAD commit plus a dirty-tree flag for result and manifest files.

    Returns:
        {"commit": HEAD sha or None, "dirty": True iff ``git status --porcelain``
        (tracked changes AND untracked, non-ignored files) is non-empty, None if
        git is unavailable, "status_porcelain": its lines (paths only)}.
    """
    cwd = repo_dir or Path(__file__).resolve().parents[1]
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None, "status_porcelain": None}
    lines = [line for line in status.splitlines() if line.strip()]
    return {"commit": head, "dirty": bool(lines), "status_porcelain": lines}


def window_summary(ws: W.WindowSet) -> dict:
    """Window, class and unlabelled counts of one participant."""
    labelled = ws.y[ws.y >= 0].astype(np.int64)
    counts = np.bincount(labelled, minlength=len(W.ACTIVITY_CLASSES))
    return {
        "n_windows": len(ws),
        "n_labelled": int(labelled.size),
        "n_unlabelled": int((ws.y < 0).sum()),
        "class_counts": {name: int(c) for name, c in zip(W.ACTIVITY_CLASSES, counts)},
        "n_label_rule_disagreements": int((ws.y != ws.y_annomode).sum()),
        "intensity_counts": {
            name: int(c) for name, c in zip(
                W.INTENSITY_CLASSES,
                np.bincount(ws.y_walmsley[ws.y_walmsley >= 0].astype(np.int64), minlength=len(W.INTENSITY_CLASSES)),
            )
        },
        "mean_purity": float(ws.purity.mean()) if len(ws) else None,
    }


def pid_dir(pid: str, processed_dir: str | Path = DEFAULT_PROCESSED_DIR) -> Path:
    return Path(processed_dir) / pid


def save_processed(pid: str, ws: W.WindowSet, processed_dir: str | Path = DEFAULT_PROCESSED_DIR,
                   extra_meta: dict | None = None) -> dict:
    """Writes the window arrays and meta.json of one participant (meta last,
    so a crash leaves no meta and the PID is redone)."""
    out = pid_dir(pid, processed_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "meta.json"
    if meta_path.exists():
        meta_path.unlink()
    for name in WINDOW_FILES:
        tmp = out / f"{name}.tmp.npy"
        np.save(tmp, getattr(ws, name))
        tmp.replace(out / f"{name}.npy")
    meta = {"pid": pid, "params_hash": params_hash(), **window_summary(ws), **(extra_meta or {})}
    with open(meta_path, "w", encoding="utf-8") as file:
        json.dump(meta, file, indent=2)
    return meta


def read_pid_meta(pid: str, processed_dir: str | Path = DEFAULT_PROCESSED_DIR) -> dict | None:
    path = pid_dir(pid, processed_dir) / "meta.json"
    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, ValueError):
        return None


def is_up_to_date(pid: str, processed_dir: str | Path = DEFAULT_PROCESSED_DIR) -> bool:
    """True if the participant's cache exists and was written with the current params."""
    meta = read_pid_meta(pid, processed_dir)
    if not meta or meta.get("params_hash") != params_hash():
        return False
    return all((pid_dir(pid, processed_dir) / f"{name}.npy").exists() for name in WINDOW_FILES)


def load_processed(pid: str, processed_dir: str | Path = DEFAULT_PROCESSED_DIR,
                   mmap: bool = True, check_params: bool = True, include_test: bool = False) -> W.WindowSet:
    """Loads one participant's cached windows (memory-mapped by default).

    Raises:
        W.TestParticipantError: For a test participant (P101-P151) unless
            include_test=True is passed explicitly.
        FileNotFoundError: If the cache for pid is missing or incomplete.
        ValueError: If check_params and the cache was written with other parameters.
    """
    refuse_test_pid(pid, include_test)
    folder = pid_dir(pid, processed_dir)
    meta = read_pid_meta(pid, processed_dir)
    if meta is None:
        raise FileNotFoundError(f"No processed cache for {pid} in {folder}; run src/scripts/preprocess.py")
    if check_params and meta.get("params_hash") != params_hash():
        raise ValueError(
            f"Cache for {pid} has params hash {meta.get('params_hash')}, expected {params_hash()}; "
            "re-run src/scripts/preprocess.py"
        )
    mode = "r" if mmap else None
    arrays = {name: np.load(folder / f"{name}.npy", mmap_mode=mode) for name in WINDOW_FILES}
    return W.WindowSet(**arrays)


def load_manifest(processed_dir: str | Path = DEFAULT_PROCESSED_DIR) -> dict:
    with open(Path(processed_dir) / MANIFEST_NAME, "r", encoding="utf-8") as file:
        return json.load(file)


def write_manifest(processed_dir: str | Path = DEFAULT_PROCESSED_DIR) -> dict:
    """Rebuilds manifest.json from the per-PID meta files that match the current params."""
    processed_dir = Path(processed_dir)
    participants = {}
    for folder in sorted(p for p in processed_dir.glob("P[0-9][0-9][0-9]") if p.is_dir()):
        meta = read_pid_meta(folder.name, processed_dir)
        if meta and meta.get("params_hash") == params_hash():
            participants[folder.name] = {k: v for k, v in meta.items() if k not in ("pid", "params_hash")}
    totals = {
        "n_participants": len(participants),
        "n_windows": sum(m["n_windows"] for m in participants.values()),
        "n_labelled": sum(m["n_labelled"] for m in participants.values()),
        "n_unlabelled": sum(m["n_unlabelled"] for m in participants.values()),
        "class_counts": {
            name: sum(m["class_counts"][name] for m in participants.values())
            for name in W.ACTIVITY_CLASSES
        },
    }
    manifest = {
        "params": PREPROCESS_PARAMS,
        "params_hash": params_hash(),
        "git_commit": git_commit(),
        "git_state": git_state(),
        "totals": totals,
        "participants": participants,
    }
    processed_dir.mkdir(parents=True, exist_ok=True)
    with open(processed_dir / MANIFEST_NAME, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)
    return manifest


def class_count_matrix(pids: list[str], processed_dir: str | Path = DEFAULT_PROCESSED_DIR) -> np.ndarray:
    """(len(pids), 10) labelled-window class counts from the per-PID meta files."""
    rows = []
    for pid in pids:
        meta = read_pid_meta(pid, processed_dir)
        if meta is None:
            raise FileNotFoundError(f"No processed cache for {pid}")
        rows.append([meta["class_counts"][name] for name in W.ACTIVITY_CLASSES])
    return np.asarray(rows, dtype=np.int64)
