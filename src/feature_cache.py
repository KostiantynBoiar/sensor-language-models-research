"""Per-participant cache of the 37 caption features: data/processed/<PID>/features.npy.

Features do not depend on the percentiles, so they are computed once per
person from the window cache and reused. features.meta.json records the
feature-parameter hash and the window-cache hash; a mismatch triggers a
recompute.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

try:
    import caption_features as cf
    import processed_cache as pc
except ImportError:
    from src import caption_features as cf
    from src import processed_cache as pc

FEATURE_FILE = "features.npy"
FEATURE_META = "features.meta.json"


CAPTION_FEATURES_SOURCE_SHA256 = pc.source_sha256(cf.__file__)
FEATURE_CACHE_SOURCE_SHA256 = pc.source_sha256(__file__)


def feature_params_hash() -> str:
    """Short SHA-256 of FEATURE_PARAMS plus the SHA-256 of the sources of
    caption_features.py and of this file (which decides how features.npy is
    computed and reused), so that any change to that code invalidates
    features.npy and the percentiles fitted on it. (Changes to windowing.py
    are covered by the window-parameter hash, pc.params_hash(), and changes to
    the level and statement rules by data_processing.caption_rules_hash(),
    both checked alongside.)"""
    blob = json.dumps(
        {
            "params": cf.FEATURE_PARAMS,
            "caption_features_source_sha256": CAPTION_FEATURES_SOURCE_SHA256,
            "feature_cache_source_sha256": FEATURE_CACHE_SOURCE_SHA256,
        },
        sort_keys=True,
    ).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def features_up_to_date(pid: str, processed_dir: str | Path = pc.DEFAULT_PROCESSED_DIR) -> bool:
    folder = pc.pid_dir(pid, processed_dir)
    try:
        meta = json.loads((folder / FEATURE_META).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        (folder / FEATURE_FILE).exists()
        and meta.get("feature_params_hash") == feature_params_hash()
        and meta.get("window_params_hash") == pc.params_hash()
    )


def load_or_compute_features(pid: str, processed_dir: str | Path = pc.DEFAULT_PROCESSED_DIR,
                             write: bool = True, mmap: bool = True, include_test: bool = False) -> np.ndarray:
    """(n, 37) float32 caption features of one participant's cached windows.

    Reads features.npy if it is up to date; otherwise computes it from the
    window cache (and writes it if write=True).

    Raises:
        windowing.TestParticipantError: For a test participant (P101-P151)
            unless include_test=True is passed explicitly.
    """
    pc.refuse_test_pid(pid, include_test)
    folder = pc.pid_dir(pid, processed_dir)
    if features_up_to_date(pid, processed_dir):
        return np.load(folder / FEATURE_FILE, mmap_mode="r" if mmap else None)
    windows = pc.load_processed(pid, processed_dir, include_test=include_test)
    features = cf.compute_features_batch(windows.X)
    if write:
        tmp = folder / "features.tmp.npy"
        np.save(tmp, features)
        tmp.replace(folder / FEATURE_FILE)
        meta = {
            "pid": pid,
            "n_windows": int(features.shape[0]),
            "feature_params_hash": feature_params_hash(),
            "window_params_hash": pc.params_hash(),
            "feature_params": cf.FEATURE_PARAMS,
        }
        (folder / FEATURE_META).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return features
