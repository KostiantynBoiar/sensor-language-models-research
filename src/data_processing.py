import hashlib
import inspect
import json
from pathlib import Path
import pandas as pd
import numpy as np

try:
    from windowing import (
        ACTIVITY_CLASSES, TestParticipantError, WindowSet, annotation_class_lookup,
        intensity_class_lookup, read_recording, resample_windows, windows_from_dataframe,
    )
    from processed_cache import is_test_pid, load_processed, params_hash as window_params_hash
    from caption_features import (
        UNDEFINED_FEATURE_GROUPS, compute_features, compute_features_batch, undefined_mask,
    )
    from feature_cache import feature_params_hash
except ImportError:
    from src.caption_features import (
        UNDEFINED_FEATURE_GROUPS, compute_features, compute_features_batch, undefined_mask,
    )
    from src.feature_cache import feature_params_hash
    from src.processed_cache import is_test_pid, load_processed, params_hash as window_params_hash
    from src.windowing import (
        ACTIVITY_CLASSES, TestParticipantError, WindowSet, annotation_class_lookup,
        intensity_class_lookup, read_recording, resample_windows, windows_from_dataframe,
    )

SPLIT_FILENAME = "capture24_split.json"
PERCENTILE_QUANTILES = (20, 40, 60, 80)
N_NUMERIC_FEATURES = 34

# One template per numeric feature, in the order compute_caption_features()
# returns them: 24 statistical (mean/std/min/max x 6 channels) + 10 structural.
NUMERIC_TEMPLATES: tuple[str, ...] = (
    # statistical: x, y, z, magnitude, pitch, roll
    "The mean of the x-axis is {level}.",
    "The variability of the x-axis is {level}.",
    "The minimum of the x-axis is {level}.",
    "The maximum of the x-axis is {level}.",

    "The mean of the y-axis is {level}.",
    "The variability of the y-axis is {level}.",
    "The minimum of the y-axis is {level}.",
    "The maximum of the y-axis is {level}.",

    "The mean of the z-axis is {level}.",
    "The variability of the z-axis is {level}.",
    "The minimum of the z-axis is {level}.",
    "The maximum of the z-axis is {level}.",

    "The mean of acceleration magnitude is {level}.",
    "The variability of acceleration magnitude is {level}.",
    "The minimum of acceleration magnitude is {level}.",
    "The maximum of acceleration magnitude is {level}.",

    "The mean of wrist pitch is {level}.",
    "The variability of wrist pitch is {level}.",
    "The minimum of wrist pitch is {level}.",
    "The maximum of wrist pitch is {level}.",

    "The mean of wrist roll is {level}.",
    "The variability of wrist roll is {level}.",
    "The minimum of wrist roll is {level}.",
    "The maximum of wrist roll is {level}.",

    # structural
    "The trend of the x-axis is {level}.",
    "The trend of the y-axis is {level}.",
    "The trend of the z-axis is {level}.",
    "The trend of acceleration magnitude is {level}.",
    "The trend of wrist pitch is {level}.",
    "The trend of wrist roll is {level}.",

    "The number of movement peaks is {level}.",
    "The number of movement drops is {level}.",

    "The dominant frequency of acceleration magnitude is {level}.",
    "The power share of the dominant frequency is {level}.",
)

# Fixed sentences for the 3 binary events (features 34, 35, 36), added when present.
# 'shift' instead of 'change': 'change' shares the stem 'chang' with the annotation
# word 'changing' ("making bed/changing linens"), which fails the label-word test.
EVENT_STATEMENTS: tuple[str, ...] = (
    "There is a still period.",
    "There is a large shift in wrist angle.",
    "There is sustained rhythmic movement.",
)

assert len(NUMERIC_TEMPLATES) == N_NUMERIC_FEATURES

# One statement per group of features that can be undefined (caption_features
# UNDEFINED_FEATURE_GROUPS). It replaces ALL level statements of that group in
# a window where the group is NaN: roll has no value when the forearm points
# up or down throughout; dominant frequency and its power share have none when
# acceleration magnitude hardly varies.
UNDEFINED_STATEMENTS: dict[str, str] = {
    "roll": "Wrist roll is undefined.",
    "no_rhythm": "There is no dominant rhythm.",
}
assert set(UNDEFINED_STATEMENTS) == set(UNDEFINED_FEATURE_GROUPS)
UNDEFINED_GROUP_NAMES: tuple[str, ...] = tuple(UNDEFINED_STATEMENTS)
NAN_ALLOWED_FEATURES: tuple[int, ...] = tuple(
    sorted(i for cols in UNDEFINED_FEATURE_GROUPS.values() for i in cols if i < N_NUMERIC_FEATURES)
)

LEVEL_NAMES: tuple[str, ...] = ("very low", "low", "medium", "high", "very high")

# Full statement vocabulary, computed once: for each numeric template its 5
# levels ('very low'..'very high'), then the 3 events, then the 2 "undefined"
# statements (appended, so the first 173 columns keep their meaning). Column
# order of the statement indicators: 34 * 5 + 3 + 2 = 175.
ALL_STATEMENTS: tuple[str, ...] = tuple(
    template.format(level=level) for template in NUMERIC_TEMPLATES for level in LEVEL_NAMES
) + EVENT_STATEMENTS + tuple(UNDEFINED_STATEMENTS[g] for g in UNDEFINED_GROUP_NAMES)
UNDEFINED_OFFSET = N_NUMERIC_FEATURES * len(LEVEL_NAMES) + len(EVENT_STATEMENTS)
"""Column of the first undefined statement in ALL_STATEMENTS (173)."""


CAPTION_RULE_FUNCTIONS: tuple[str, ...] = (
    "unreachable_levels",
    "DataProcessing.fit_percentiles",
    "DataProcessing._value_to_level",
    "DataProcessing._statement_indices",
    "DataProcessing.features_to_statements",
    "DataProcessing.features_to_caption",
    "DataProcessing.features_to_indicators",
    "DataProcessing.features_to_levels_batch",
    "DataProcessing.features_to_indicators_batch",
)
"""The level and statement code whose source is part of caption_rules_hash()."""


def caption_rules_hash() -> str:
    """Short SHA-256 of the level and statement rules: templates, event and
    undefined statements, level names, quantiles, ALL_STATEMENTS as an ordered
    list (the indicator column order) and the source of CAPTION_RULE_FUNCTIONS.
    Recorded with the fitted percentiles; a change makes them stale (other
    edits of this file do not)."""
    sources = {}
    for name in CAPTION_RULE_FUNCTIONS:
        obj = globals()[name.split(".")[0]]
        for attr in name.split(".")[1:]:
            obj = getattr(obj, attr)
        sources[name] = hashlib.sha256(inspect.getsource(obj).encode()).hexdigest()
    blob = json.dumps(
        {
            "numeric_templates": NUMERIC_TEMPLATES,
            "event_statements": EVENT_STATEMENTS,
            "undefined_statements": UNDEFINED_STATEMENTS,
            "level_names": LEVEL_NAMES,
            "quantiles": PERCENTILE_QUANTILES,
            "all_statements_ordered": list(ALL_STATEMENTS),
            "sources": sources,
        },
        sort_keys=True,
    ).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def unreachable_levels(cuts) -> list[str]:
    """Levels that no value can reach for 4 cut points (right-closed bins).

    Level i in 1..3 is the bin (c_i, c_{i+1}] and is empty iff c_i == c_{i+1};
    'very low' (v <= c1) and 'very high' (v > c4) are always reachable.
    """
    cuts = np.asarray(cuts, dtype=np.float64)
    return [LEVEL_NAMES[i] for i in range(1, 4) if cuts[i - 1] == cuts[i]]


def percentile_tie_report(percentiles: np.ndarray) -> dict[int, dict]:
    """Features with tied cut points.

    Returns:
        {feature index: {"template", "cuts" (list of 4), "unreachable" (level
        names), "degenerate" (all 4 cut points equal)}} for every feature with
        at least one tie.
    """
    report = {}
    for idx in range(percentiles.shape[1]):
        cuts = percentiles[:, idx]
        if np.any(np.diff(cuts) == 0):
            report[idx] = {
                "template": NUMERIC_TEMPLATES[idx].format(level="..."),
                "cuts": [float(c) for c in cuts],
                "unreachable": unreachable_levels(cuts),
                "degenerate": bool(cuts[0] == cuts[-1]),
            }
    return report


def load_split(split_path: str | Path) -> dict:
    """Loads the participant split file written by scripts/splitter.py.

    Args:
        split_path: Path to capture24_split.json.

    Returns:
        Dictionary with keys 'seed' (int) and 'train', 'validation', 'test'
        (sorted lists of participant IDs such as 'P001'), plus 'method' and
        'description' when the file has them.

    Raises:
        FileNotFoundError: If the split file does not exist.
        KeyError: If one of the required keys is missing.
    """
    split_path = Path(split_path)
    if not split_path.exists():
        raise FileNotFoundError(f"Split file not found at {split_path}")
    with open(split_path, "r", encoding="utf-8") as file:
        raw = json.load(file)
    missing = [key for key in ("seed", "train", "validation", "test") if key not in raw]
    if missing:
        raise KeyError(f"Split file {split_path} is missing keys: {missing}")
    split = {
        "seed": raw["seed"],
        "train": sorted(raw["train"]),
        "validation": sorted(raw["validation"]),
        "test": sorted(raw["test"]),
    }
    for key in ("method", "description"):
        if key in raw:
            split[key] = raw[key]
    return split


def percentile_meta_path(percentiles_path: str | Path) -> Path:
    """Returns the provenance file that accompanies a percentiles .npy file.

    'feature_percentiles.npy' -> 'feature_percentiles.meta.json' (same folder).
    """
    percentiles_path = Path(percentiles_path)
    return percentiles_path.with_name(percentiles_path.stem + ".meta.json")


class PercentileProvenanceError(ValueError):
    """Raised when saved percentiles cannot be traced to exactly the training split."""


def file_sha256(path: str | Path) -> str:
    """Hex SHA-256 of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def assess_percentile_provenance(percentiles_path: str | Path, split: dict) -> dict:
    """Compares a percentiles file's provenance meta with the participant split.

    Never raises on a missing or malformed meta file; problems are reported instead.

    Args:
        percentiles_path: Path to the .npy written by DataProcessing.save_percentiles().
        split: Output of load_split().

    Returns:
        Dictionary with keys
            meta_file (str), meta_file_exists (bool), meta_error (str | None),
            meta (dict | None), sha256_matches (bool), split_seed_matches (bool),
            pids_match_train_exactly (bool), missing_train_pids, extra_pids,
            duplicate_pids, leaked_validation_pids, leaked_test_pids (sorted lists),
            n_windows (int | None), feature_params_hash_matches,
            window_params_hash_matches, caption_rules_hash_matches (bool),
            problems (list[str]) and ok (bool).
        ok is True iff the meta file exists and is well formed, its sha256 equals
        the .npy's, its seed equals the split seed, its participant IDs equal
        split['train'] exactly (order-insensitive, without duplicates), and its
        feature_params_hash, window_params_hash and caption_rules_hash equal the
        current ones (which include the source of caption_features.py,
        feature_cache.py, windowing.py and the level/statement code of this
        file), i.e. the percentiles are not stale.
    """
    percentiles_path = Path(percentiles_path)
    meta_path = percentile_meta_path(percentiles_path)
    train_set = set(split["train"])
    result = {
        "meta_file": str(meta_path),
        "meta_file_exists": meta_path.exists(),
        "meta_error": None,
        "meta": None,
        "sha256_matches": False,
        "split_seed_matches": False,
        "pids_match_train_exactly": False,
        "missing_train_pids": sorted(train_set),
        "extra_pids": [],
        "duplicate_pids": [],
        "leaked_validation_pids": [],
        "leaked_test_pids": [],
        "n_windows": None,
        "feature_params_hash_matches": False,
        "window_params_hash_matches": False,
        "caption_rules_hash_matches": False,
        "problems": [],
        "ok": False,
    }
    problems = result["problems"]

    if not meta_path.exists():
        problems.append(f"provenance file {meta_path} is missing (percentiles of unknown origin)")
        return result
    try:
        with open(meta_path, "r", encoding="utf-8") as file:
            meta = json.load(file)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        result["meta_error"] = f"cannot read {meta_path}: {error}"
        problems.append(result["meta_error"])
        return result
    if not isinstance(meta, dict):
        result["meta_error"] = f"{meta_path} does not contain a JSON object"
        problems.append(result["meta_error"])
        return result
    result["meta"] = meta

    pids = meta.get("participant_ids")
    if not isinstance(pids, list) or not all(isinstance(pid, str) for pid in pids):
        result["meta_error"] = "'participant_ids' must be a list of participant ID strings"
        problems.append(result["meta_error"])
        pids = []

    used = set(pids)
    result["duplicate_pids"] = sorted({pid for pid in pids if pids.count(pid) > 1})
    result["missing_train_pids"] = sorted(train_set - used)
    result["extra_pids"] = sorted(used - train_set)
    result["leaked_validation_pids"] = sorted(used & set(split["validation"]))
    result["leaked_test_pids"] = sorted(used & set(split["test"]))
    result["pids_match_train_exactly"] = (
        result["meta_error"] is None
        and used == train_set
        and not result["duplicate_pids"]
        and len(used) > 0
    )
    result["split_seed_matches"] = meta.get("split_seed") == split["seed"]
    n_windows = meta.get("n_windows")
    result["n_windows"] = n_windows if isinstance(n_windows, int) else None

    recorded_hash = meta.get("sha256")
    actual_hash = file_sha256(percentiles_path) if percentiles_path.exists() else None
    result["sha256_matches"] = isinstance(recorded_hash, str) and recorded_hash == actual_hash

    if result["leaked_validation_pids"]:
        problems.append(f"validation participants used: {result['leaked_validation_pids']}")
    if result["leaked_test_pids"]:
        problems.append(f"test participants used: {result['leaked_test_pids']}")
    if result["meta_error"] is None and not result["pids_match_train_exactly"]:
        problems.append(
            f"participant IDs differ from the train split (missing {result['missing_train_pids']}, "
            f"extra {result['extra_pids']}, duplicated {result['duplicate_pids']})"
        )
    if not result["split_seed_matches"]:
        problems.append(f"split seed {meta.get('split_seed')!r} != split file seed {split['seed']!r}")
    if not result["sha256_matches"]:
        problems.append("sha256 in the provenance file does not match the .npy file")

    current = {
        "feature_params_hash": feature_params_hash(),
        "window_params_hash": window_params_hash(),
        "caption_rules_hash": caption_rules_hash(),
    }
    for key, value in current.items():
        matches = meta.get(key) == value
        result[f"{key}_matches"] = matches
        if not matches:
            problems.append(
                f"stale percentiles: {key} {meta.get(key)!r} != current {value!r} "
                "(feature, windowing or level/statement code or parameters changed; re-run src/scripts/fit_percentiles.py)"
            )

    result["ok"] = not problems
    return result


class DataProcessing:
    ACTIVITY_CLASSES = list(ACTIVITY_CLASSES)
    LEVELS = list(LEVEL_NAMES)

    def __init__(self, data_dir, split_dir, processed_dir=None):
        self.data_dir = Path(data_dir)
        self.split_dir = Path(split_dir)
        # default: data/capture24 -> data/processed
        self.processed_dir = (
            Path(processed_dir) if processed_dir is not None else self.data_dir.parent / "processed"
        )
        self.ann_dict = self._load_annotation_dict()
        self.class_lookup = annotation_class_lookup(self.ann_dict)
        self.intensity_lookup = intensity_class_lookup(self.ann_dict)
        # (4, 34) cut points; None until fit_percentiles() or load_percentiles().
        self.percentiles: np.ndarray | None = None
        self.percentiles_n_windows: int | None = None
        self.percentiles_participant_ids: list[str] | None = None
        self.percentiles_meta: dict | None = None
        self.percentiles_n_defined: dict[int, int] | None = None

    def load_split(self) -> dict:
        """Loads train/validation/test participant lists from split_dir.

        Returns:
            Dictionary with 'seed', 'train', 'validation' and 'test' (see load_split()).
        """
        return load_split(self.split_dir / SPLIT_FILENAME)

    def _load_annotation_dict(self) -> pd.DataFrame:
        path = self.data_dir / "annotation-label-dictionary.csv"
        df = pd.read_csv(path)
        return df.set_index("annotation")

    def load(self, participant_id: str, include_test: bool = False) -> pd.DataFrame:
        """Reads the raw CSV of one participant (time, x, y, z, annotation).

        Raises:
            TestParticipantError: For a test participant (P101-P151) unless
                include_test=True is passed explicitly.
        """
        if is_test_pid(participant_id) and include_test is not True:
            raise TestParticipantError(
                f"Refusing to read test participant {participant_id}; pass include_test=True explicitly."
            )
        return read_recording(self.data_dir / f"{participant_id}.csv.gz", include_test=include_test)

    def load_processed(self, participant_id: str, mmap: bool = True) -> WindowSet:
        """Loads a participant's cached windows (written by scripts/preprocess.py),
        memory-mapped by default. See processed_cache.load_processed."""
        return load_processed(participant_id, self.processed_dir, mmap=mmap)

    def resample_window(self, xyz_100hz: np.ndarray) -> np.ndarray:
        """Resamples one (1000, 3) 100 Hz window to (300, 3) float32 at 30 Hz
        (polyphase, anti-aliased; see windowing.resample_windows)."""
        return resample_windows(xyz_100hz)

    def map_label(self, raw_annotation) -> str | None:
        """Maps a raw annotation string to one of the 10 classes.

        Looks up the 'label:WillettsSpecific2018' column by name. Returns None
        for NaN/None, unknown annotations and labels outside ACTIVITY_CLASSES.
        Duplicate dictionary rows resolve to the first occurrence.
        """
        if not isinstance(raw_annotation, str):
            return None
        idx = self.class_lookup.get(raw_annotation)
        return None if idx is None else self.ACTIVITY_CLASSES[idx]

    def extract_windows(self, df: pd.DataFrame) -> WindowSet:
        """Cuts a raw recording into benchmark 10-s windows (see windowing.py).

        Vectorised: the time column is parsed once, window ids come from the
        timestamps, and full windows are reshaped and resampled in one go.
        Unlabelled windows are kept with label -1.

        Returns:
            WindowSet with X (n, 300, 3) float32, y (n,) int8, t (n,) int64 ns,
            purity (n,) float32, y_annomode (n,) int8 and y_walmsley (n,) int8
            (Walmsley2020 intensity class).
        """
        return windows_from_dataframe(df, self.class_lookup, self.intensity_lookup)

    def fit_percentiles(
        self, train_features: np.ndarray, participant_ids: list[str]
    ) -> np.ndarray:
        """Fits the level cut points on training-people windows.

        Must only be called with windows from the training split (see
        load_split()['train']); validation and test people must not be included.
        The participant IDs are recorded here so that save_percentiles() writes
        the list that was actually used.

        NaN-aware: the features of UNDEFINED_FEATURE_GROUPS (roll; dominant
        frequency and power share) are NaN where undefined, and their cut
        points are fitted on the windows where they are defined only
        (np.nanpercentile). The number of defined windows per feature is
        recorded and written to the provenance meta.

        Args:
            train_features: (N, 37) caption features (only the first 34 numeric
                columns are used).
            participant_ids: IDs of the people whose windows make up train_features.

        Returns:
            (4, 34) array of the 20th, 40th, 60th and 80th percentiles; also
            stored in self.percentiles.

        Raises:
            ValueError: If train_features is not 2-D with at least 34 columns, is
                empty, contains inf, NaN outside the undefined groups, or a
                feature with no defined value, or if participant_ids is
                empty, not a list of strings, or has duplicates.
        """
        train_features = np.asarray(train_features)
        if train_features.ndim != 2 or train_features.shape[1] < N_NUMERIC_FEATURES:
            raise ValueError(
                f"Expected (N, >= {N_NUMERIC_FEATURES}) features, got {train_features.shape}"
            )
        if train_features.shape[0] == 0:
            raise ValueError("Cannot fit percentiles on zero windows.")
        numeric = train_features[:, :N_NUMERIC_FEATURES].astype(np.float64)
        if np.isinf(numeric).any():
            raise ValueError("Training features contain infinite values.")
        nan = np.isnan(numeric)
        bad = sorted(set(np.flatnonzero(nan.any(axis=0))) - set(NAN_ALLOWED_FEATURES))
        if bad:
            raise ValueError(f"Training features contain NaN in columns {bad}, which are never undefined.")
        n_defined = (~nan).sum(axis=0)
        if np.any(n_defined == 0):
            raise ValueError(f"No defined value for features {np.flatnonzero(n_defined == 0).tolist()}.")
        participant_ids = list(participant_ids)
        if not participant_ids or not all(isinstance(pid, str) for pid in participant_ids):
            raise ValueError("participant_ids must be a non-empty list of ID strings.")
        if len(set(participant_ids)) != len(participant_ids):
            raise ValueError("participant_ids contains duplicates.")

        self.percentiles = np.nanpercentile(numeric, PERCENTILE_QUANTILES, axis=0)
        self.percentiles_n_windows = int(train_features.shape[0])
        self.percentiles_n_defined = {int(i): int(n_defined[i]) for i in NAN_ALLOWED_FEATURES}
        self.percentiles_participant_ids = sorted(participant_ids)
        self.percentiles_meta = None
        return self.percentiles

    def save_percentiles(
        self, path: str | Path, split_seed: int, extra_meta: dict | None = None
    ) -> Path:
        """Saves fitted percentiles plus a provenance file next to them.

        Writes `path` (.npy, shape (4, 34)) and `<stem>.meta.json` containing the
        participant IDs recorded by fit_percentiles(), the split seed, the number
        of windows and the sha256 of the written .npy. load_percentiles() and
        DataValidator use the meta file to check for leakage and staleness.

        Args:
            path: Destination .npy path.
            split_seed: The 'seed' value of the split file the IDs came from.
            extra_meta: Additional provenance entries (e.g. labelled/unlabelled
                window counts); they cannot override the core entries.

        Returns:
            Path of the written meta file.

        Raises:
            RuntimeError: If percentiles have not been fitted in this object.
        """
        if self.percentiles is None or self.percentiles_participant_ids is None:
            raise RuntimeError("Percentiles are not fitted; call fit_percentiles() first.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, self.percentiles)

        meta = dict(extra_meta or {})
        meta.update({
            "feature_params_hash": feature_params_hash(),
            "window_params_hash": window_params_hash(),
            "caption_rules_hash": caption_rules_hash(),
            "participant_ids": list(self.percentiles_participant_ids),
            "n_participants": len(self.percentiles_participant_ids),
            "split_seed": split_seed,
            "n_windows": self.percentiles_n_windows,
            "quantiles": list(PERCENTILE_QUANTILES),
            "nan_aware": {
                "method": "numpy.nanpercentile: features that can be undefined (NaN) are fitted on the "
                          "windows where they are defined only",
                "undefined_feature_groups": {k: list(v) for k, v in UNDEFINED_FEATURE_GROUPS.items()},
                "n_defined_windows": {str(k): v for k, v in (self.percentiles_n_defined or {}).items()},
            },
            "shape": list(self.percentiles.shape),
            "sha256": file_sha256(path),
        })
        meta_path = percentile_meta_path(path)
        with open(meta_path, "w", encoding="utf-8") as file:
            json.dump(meta, file, indent=4)
        self.percentiles_meta = meta
        return meta_path

    def load_percentiles(self, path: str | Path, require_provenance: bool = True) -> np.ndarray:
        """Loads saved percentiles and checks their provenance.

        Args:
            path: Path to a .npy file written by save_percentiles().
            require_provenance: If True (default), the meta file must exist, its
                sha256 must match the .npy, its seed must match the split file and
                its participant IDs must equal load_split()['train'] exactly. Pass
                False only in tests or for debugging.

        Returns:
            (4, 34) percentile array; also stored in self.percentiles. The meta
            file contents (or None if missing/unreadable) are stored in
            self.percentiles_meta.

        Raises:
            FileNotFoundError: If the .npy file (or, with provenance required, the
                split file) does not exist.
            ValueError: If the array is not (4, 34) or its rows are not non-decreasing.
            PercentileProvenanceError: If provenance is required and any check fails.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Percentiles file not found at {path}")
        percentiles = np.load(path)
        expected_shape = (len(PERCENTILE_QUANTILES), N_NUMERIC_FEATURES)
        if percentiles.shape != expected_shape:
            raise ValueError(f"Expected percentiles of shape {expected_shape}, got {percentiles.shape}")
        if not np.all(np.diff(percentiles, axis=0) >= -1e-9):
            raise ValueError("Percentile cut points are not non-decreasing.")

        if require_provenance:
            assessment = assess_percentile_provenance(path, self.load_split())
            if not assessment["ok"]:
                raise PercentileProvenanceError(
                    f"Refusing to load {path}: " + "; ".join(assessment["problems"])
                )
            meta = assessment["meta"]
        else:
            meta = None
            meta_path = percentile_meta_path(path)
            try:
                with open(meta_path, "r", encoding="utf-8") as file:
                    meta = json.load(file)
            except (OSError, ValueError):
                meta = None
            if not isinstance(meta, dict):
                meta = None

        self.percentiles = percentiles
        self.percentiles_meta = meta
        self.percentiles_n_windows = meta.get("n_windows") if meta else None
        pids = meta.get("participant_ids") if meta else None
        self.percentiles_participant_ids = list(pids) if isinstance(pids, list) else None
        return percentiles

    def _value_to_level(self, value: float, feature_idx: int) -> str:
        """Maps one numeric feature value to one of the 5 levels.

        The 4 cut points c1 <= c2 <= c3 <= c4 (20/40/60/80th training
        percentiles) define right-closed bins:

            very low: v <= c1,  low: c1 < v <= c2,  medium: c2 < v <= c3,
            high: c3 < v <= c4,  very high: v > c4

        i.e. level index = number of cut points strictly below v
        (np.searchsorted(cuts, v, side="left")). A value exactly at a cut point
        goes to the lower bin. This matters for zero-inflated discrete features
        (peak/drop counts): with cuts (0, 0, 0, 2) a window with 0 peaks is
        'very low' (not 'high', as a left-closed rule would say), 1-2 peaks are
        'high' and more are 'very high'; 'low' and 'medium' are unreachable
        (empty bins between tied cuts). Values below the training minimum map
        to 'very low', values above the training maximum to 'very high'.

        Args:
            value: Feature value.
            feature_idx: Index of the feature (0..33).

        Returns:
            One of LEVELS.

        Raises:
            RuntimeError: If percentiles are not fitted or loaded.
            ValueError: If value is NaN (an undefined feature has no level; its
                group gets one UNDEFINED_STATEMENTS sentence instead).
        """
        if self.percentiles is None:
            raise RuntimeError(
                "Percentiles are not fitted or loaded; call fit_percentiles() on training "
                "features or load_percentiles() before writing captions."
            )
        if np.isnan(value):
            raise ValueError(f"Feature {feature_idx} is NaN; cannot assign a level.")
        cuts = self.percentiles[:, feature_idx]   # shape (4,)
        level_idx = int(np.searchsorted(cuts, value, side="left"))
        return self.LEVELS[level_idx]

    @classmethod
    def all_statements(cls) -> list[str]:
        """Enumerates the full statement vocabulary (34 * 5 + 3 + 2 = 175 statements).

        Order: for each numeric template (feature order), its 5 levels from
        'very low' to 'very high'; then the 3 event statements; then the 2
        undefined statements ('Wrist roll is undefined.', 'There is no dominant
        rhythm.'). This order defines the columns of features_to_indicators().
        Returns a copy of the precomputed ALL_STATEMENTS.
        """
        return list(ALL_STATEMENTS)

    def _statement_indices(self, features: np.ndarray) -> list[int]:
        """Returns the all_statements() indices of a window's statements, in caption order.

        Caption order is feature order. A group of undefined features (all NaN)
        contributes its single UNDEFINED_STATEMENTS sentence at the position of
        the group's first feature and no level statements.
        """
        features = np.asarray(features)
        if features.shape != (N_NUMERIC_FEATURES + len(EVENT_STATEMENTS),):
            raise ValueError(f"Expected a (37,) feature vector, got {features.shape}")
        undefined = {name: bool(v[0]) for name, v in undefined_mask(features).items()}
        undefined_at = {}
        for g, name in enumerate(UNDEFINED_GROUP_NAMES):
            if undefined[name]:
                for col in UNDEFINED_FEATURE_GROUPS[name]:
                    undefined_at[col] = (g, col == min(UNDEFINED_FEATURE_GROUPS[name]))
        n_levels = len(self.LEVELS)
        indices = []
        for i, val in enumerate(features[:N_NUMERIC_FEATURES]):
            if i in undefined_at:
                g, first = undefined_at[i]
                if first:
                    indices.append(UNDEFINED_OFFSET + g)
                continue
            level_idx = self.LEVELS.index(self._value_to_level(float(val), i))
            indices.append(i * n_levels + level_idx)
        offset = N_NUMERIC_FEATURES * n_levels
        for j, val in enumerate(features[N_NUMERIC_FEATURES:]):
            if val > 0.5:
                indices.append(offset + j)
        return indices

    def features_to_statements(self, features: np.ndarray) -> list[str]:
        """
        Convert the 37 caption features into a list of statements.
        features: (37,) array
        returns: list of statements: 34 level statements plus 0-3 event
            statements; where roll is undefined its 5 level statements are
            replaced by "Wrist roll is undefined.", and without a rhythm the 2
            dominant-frequency statements by "There is no dominant rhythm."
            So 29-37 statements in all (29: roll and rhythm undefined, no
            events; 37: all defined, all 3 events).

        Levels come from the fitted training percentiles (see _value_to_level());
        raises RuntimeError if percentiles are not fitted or loaded.
        """
        return [ALL_STATEMENTS[idx] for idx in self._statement_indices(features)]

    def features_to_caption(self, features: np.ndarray) -> str:
        """Returns the caption: the window's statements joined by single spaces."""
        return " ".join(self.features_to_statements(features))

    def features_to_indicators(self, features: np.ndarray) -> np.ndarray:
        """Returns the statement indicators used by the rule baseline.

        Args:
            features: (37,) caption feature vector.

        Returns:
            (175,) float32 0/1 vector; entry k is 1 iff all_statements()[k] is in
            the window's caption.
        """
        indicators = np.zeros(len(ALL_STATEMENTS), dtype=np.float32)
        indicators[self._statement_indices(features)] = 1.0
        return indicators

    def features_to_levels_batch(self, features: np.ndarray) -> np.ndarray:
        """Vectorised _value_to_level for many windows.

        Args:
            features: (N, 37) caption features.

        Returns:
            (N, 34) int64 level indices into LEVELS; same right-closed rule as
            _value_to_level (number of cut points strictly below the value);
            -1 where the feature is undefined (NaN in an UNDEFINED_FEATURE_GROUPS
            group).

        Raises:
            RuntimeError: If percentiles are not fitted or loaded.
            ValueError: If features is not (N, 37), a feature outside the
                undefined groups is NaN, or a group is only partly NaN.
        """
        if self.percentiles is None:
            raise RuntimeError(
                "Percentiles are not fitted or loaded; call fit_percentiles() on training "
                "features or load_percentiles() before writing captions."
            )
        features = np.asarray(features)
        n_features = N_NUMERIC_FEATURES + len(EVENT_STATEMENTS)
        if features.ndim != 2 or features.shape[1] != n_features:
            raise ValueError(f"Expected (N, {n_features}) features, got {features.shape}")
        undefined_mask(features)                    # raises on NaN outside the groups
        numeric = features[:, :N_NUMERIC_FEATURES]
        # (N, 34, 1) > (1, 34, 4) -> count the cut points strictly below the value
        cuts = self.percentiles.T[None, :, :]
        levels = (numeric[:, :, None] > cuts).sum(axis=2).astype(np.int64)
        return np.where(np.isnan(numeric), -1, levels)

    def features_to_indicators_batch(self, features: np.ndarray) -> np.ndarray:
        """Vectorised features_to_indicators for many windows.

        Args:
            features: (N, 37) caption features.

        Returns:
            (N, 175) uint8 0/1 matrix in ALL_STATEMENTS column order; row n equals
            features_to_indicators(features[n]).
        """
        levels = self.features_to_levels_batch(features)
        undefined = undefined_mask(features)
        n_windows = levels.shape[0]
        n_levels = len(LEVEL_NAMES)
        indicators = np.zeros((n_windows, len(ALL_STATEMENTS)), dtype=np.uint8)
        rows, feats = np.nonzero(levels >= 0)
        indicators[rows, feats * n_levels + levels[rows, feats]] = 1
        offset = N_NUMERIC_FEATURES * n_levels
        indicators[:, offset:UNDEFINED_OFFSET] = np.asarray(features)[:, N_NUMERIC_FEATURES:] > 0.5
        for g, name in enumerate(UNDEFINED_GROUP_NAMES):
            indicators[:, UNDEFINED_OFFSET + g] = undefined[name]
        return indicators

    def compute_caption_features(self, window: np.ndarray) -> np.ndarray:
        """37 caption features of one (300, 3) window at 30 Hz, float32.

        See caption_features.py for the definitions and the fixed physical
        thresholds (gravity filter, peak prominence, frequency band, events).
        """
        return compute_features(window)

    def compute_caption_features_batch(self, windows: np.ndarray) -> np.ndarray:
        """Vectorised compute_caption_features: (N, 300, 3) -> (N, 37) float32."""
        return compute_features_batch(windows)
