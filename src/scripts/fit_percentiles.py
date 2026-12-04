"""Fits the caption-level percentiles on ALL windows of the training people.

Researcher's decision: the cut points are fitted on every window of the 80
training people, labelled and unlabelled alike; labels play no role in
building the rules. Validation and test people never influence them.

Reads windows from the preprocessing cache (src/scripts/preprocess.py), computes the
37 caption features with the batch path and caches them per person in
data/processed/<PID>/features.npy for the training AND validation people
(features do not depend on the percentiles). Test people are not touched.

Run from the repository root: ./venv/bin/python src/scripts/fit_percentiles.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/

import numpy as np

import caption_features as cf
import feature_cache as fc
import processed_cache as pc
from data_processing import DataProcessing

PERCENTILES_PATH = Path("data/splits/feature_percentiles.npy")
PROCESSED_DIR = Path("data/processed")


def collect_features(pids: list[str], processed_dir: Path) -> tuple[np.ndarray, int, int]:
    """Stacked features of the given people plus their labelled/unlabelled window counts."""
    parts, n_labelled, n_unlabelled = [], 0, 0
    for pid in pids:
        if pc.is_test_pid(pid):
            raise ValueError(f"Refusing to use test participant {pid}")
        features = np.asarray(fc.load_or_compute_features(pid, processed_dir))
        y = np.asarray(pc.load_processed(pid, processed_dir).y)
        if len(y) != len(features):
            raise ValueError(f"{pid}: {len(features)} feature rows but {len(y)} windows")
        parts.append(features)
        n_labelled += int((y >= 0).sum())
        n_unlabelled += int((y < 0).sum())
    return np.concatenate(parts), n_labelled, n_unlabelled


def main() -> None:
    dp = DataProcessing(data_dir="data/capture24", split_dir="data/splits", processed_dir=PROCESSED_DIR)
    split = dp.load_split()
    train_pids = split["train"]

    start = time.time()
    # cache validation features too (independent of the percentiles)
    for pid in split["validation"]:
        fc.load_or_compute_features(pid, PROCESSED_DIR)
    train_features, n_labelled, n_unlabelled = collect_features(train_pids, PROCESSED_DIR)
    print(
        f"Collected {train_features.shape[0]} windows ({n_labelled} labelled, {n_unlabelled} "
        f"unlabelled) from {len(train_pids)} training participants in {time.time() - start:.0f}s"
    )

    dp.fit_percentiles(train_features, train_pids)
    meta_path = dp.save_percentiles(
        PERCENTILES_PATH,
        split_seed=split["seed"],
        extra_meta={
            "fitted_on": "all windows of the training people (labelled and unlabelled); for features "
                         "that can be undefined, the windows where they are defined (see nan_aware)",
            "n_labelled_windows": n_labelled,
            "n_unlabelled_windows": n_unlabelled,
            "split_method": split.get("method"),
            "feature_params_hash": fc.feature_params_hash(),
            "window_params_hash": pc.params_hash(),
            "n_windows_undefined": {
                name: int(mask.sum()) for name, mask in cf.undefined_mask(train_features).items()
            },
            "git_commit": pc.git_commit(),
            "git_state": pc.git_state(),
        },
    )
    print(f"Saved percentiles to {PERCENTILES_PATH} (provenance: {meta_path})")


if __name__ == "__main__":
    main()
