import hashlib
import json
from pathlib import Path
import pandas as pd
import numpy as np
from scipy import signal

try:
    from windowing import (
        ACTIVITY_CLASSES, WindowSet, annotation_class_lookup, read_recording,
        resample_windows, windows_from_dataframe,
    )
    from processed_cache import load_processed
except ImportError:
    from src.processed_cache import load_processed
    from src.windowing import (
        ACTIVITY_CLASSES, WindowSet, annotation_class_lookup, read_recording,
        resample_windows, windows_from_dataframe,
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

    "The mean of overall movement is {level}.",
    "The variability of overall movement is {level}.",
    "The minimum of overall movement is {level}.",
    "The maximum of overall movement is {level}.",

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
    "The trend of overall movement is {level}.",
    "The trend of wrist pitch is {level}.",
    "The trend of wrist roll is {level}.",

    "The number of movement peaks is {level}.",
    "The number of movement drops is {level}.",

    "The dominant frequency of overall movement is {level}.",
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

LEVEL_NAMES: tuple[str, ...] = ("very low", "low", "medium", "high", "very high")

# Full statement vocabulary, computed once: for each numeric template its 5
# levels ('very low'..'very high'), then the 3 events. Column order of the
# statement indicators.
ALL_STATEMENTS: tuple[str, ...] = tuple(
    template.format(level=level) for template in NUMERIC_TEMPLATES for level in LEVEL_NAMES
) + EVENT_STATEMENTS


def load_split(split_path: str | Path) -> dict:
    """Loads the participant split file written by scripts/splitter.py.

    Args:
        split_path: Path to capture24_split.json.

    Returns:
        Dictionary with keys 'seed' (int) and 'train', 'validation', 'test'
        (sorted lists of participant IDs such as 'P001').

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
    return {
        "seed": raw["seed"],
        "train": sorted(raw["train"]),
        "validation": sorted(raw["validation"]),
        "test": sorted(raw["test"]),
    }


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
            n_windows (int | None), problems (list[str]) and ok (bool).
        ok is True iff the meta file exists and is well formed, its sha256 equals
        the .npy's, its seed equals the split seed and its participant IDs equal
        split['train'] exactly (order-insensitive, without duplicates).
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
        # (4, 34) cut points; None until fit_percentiles() or load_percentiles().
        self.percentiles: np.ndarray | None = None
        self.percentiles_n_windows: int | None = None
        self.percentiles_participant_ids: list[str] | None = None
        self.percentiles_meta: dict | None = None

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

    def load(self, participant_id: str) -> pd.DataFrame:
        """Reads the raw CSV of one participant (time, x, y, z, annotation)."""
        return read_recording(self.data_dir / f"{participant_id}.csv.gz")

    def load_processed(self, participant_id: str, mmap: bool = True) -> WindowSet:
        """Loads a participant's cached windows (written by preprocess.py),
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
            purity (n,) float32 and y_annomode (n,) int8.
        """
        return windows_from_dataframe(df, self.class_lookup)

    def _statistical_features(self, channels) -> list:
        """24 features: mean, std, min, max of each of the 6 channels."""
        features = []
        for ch in channels:
            features.extend([
                float(ch.mean()),
                float(ch.std()),
                float(ch.min()),
                float(ch.max()),
            ])
        return features

    def _structural_features(self, channels, magnitude) -> list:
        """10 structural features."""
        features = []
        t = np.arange(len(magnitude))

        # Trend (slope) of each channel
        for ch in channels:
            slope = np.polyfit(t, ch, 1)[0]
            features.append(float(slope))

        # Peaks and drops in overall movement
        mag = magnitude
        peaks = np.where((mag[1:-1] > mag[:-2]) & (mag[1:-1] > mag[2:]))[0]
        drops = np.where((mag[1:-1] < mag[:-2]) & (mag[1:-1] < mag[2:]))[0]
        features.append(float(len(peaks)))
        features.append(float(len(drops)))

        # Dominant frequency + power share
        fft = np.fft.rfft(mag)
        power = np.abs(fft)**2
        freqs = np.fft.rfftfreq(len(mag), d=1/30)
        if power.sum() > 0:
            dom_idx = np.argmax(power[1:]) + 1
            features.append(float(freqs[dom_idx]))
            features.append(float(power[dom_idx] / power.sum()))
        else:
            features.extend([0.0, 0.0])

        return features

    def _event_features(self, magnitude, pitch) -> list:
        """3 binary event features."""
        # Still period
        still = float(np.mean(np.abs(magnitude) < 0.05) > 0.7)

        # Large change in wrist angle
        angle_change = float(np.max(np.abs(np.diff(pitch))) > np.deg2rad(30))

        # Sustained rhythmic movement
        fft = np.fft.rfft(magnitude)
        power = np.abs(fft)**2
        freqs = np.fft.rfftfreq(len(magnitude), d=1/30)
        dom_idx = np.argmax(power[1:]) + 1 if power.sum() > 0 else 0
        rhythmic = float(
            (0.5 < freqs[dom_idx] < 3.0) and (power[dom_idx] / (power.sum() + 1e-8) > 0.3)
        )

        return [still, angle_change, rhythmic]

    def fit_percentiles(
        self, train_features: np.ndarray, participant_ids: list[str]
    ) -> np.ndarray:
        """Fits the level cut points on training-people windows.

        Must only be called with windows from the training split (see
        load_split()['train']); validation and test people must not be included.
        The participant IDs are recorded here so that save_percentiles() writes
        the list that was actually used.

        Args:
            train_features: (N, 37) caption features (only the first 34 numeric
                columns are used).
            participant_ids: IDs of the people whose windows make up train_features.

        Returns:
            (4, 34) array of the 20th, 40th, 60th and 80th percentiles; also
            stored in self.percentiles.

        Raises:
            ValueError: If train_features is not 2-D with at least 34 columns, is
                empty, or contains non-finite values, or if participant_ids is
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
        if not np.all(np.isfinite(numeric)):
            raise ValueError("Training features contain non-finite values.")
        participant_ids = list(participant_ids)
        if not participant_ids or not all(isinstance(pid, str) for pid in participant_ids):
            raise ValueError("participant_ids must be a non-empty list of ID strings.")
        if len(set(participant_ids)) != len(participant_ids):
            raise ValueError("participant_ids contains duplicates.")

        self.percentiles = np.percentile(numeric, PERCENTILE_QUANTILES, axis=0)
        self.percentiles_n_windows = int(train_features.shape[0])
        self.percentiles_participant_ids = sorted(participant_ids)
        self.percentiles_meta = None
        return self.percentiles

    def save_percentiles(self, path: str | Path, split_seed: int) -> Path:
        """Saves fitted percentiles plus a provenance file next to them.

        Writes `path` (.npy, shape (4, 34)) and `<stem>.meta.json` containing the
        participant IDs recorded by fit_percentiles(), the split seed, the number
        of windows and the sha256 of the written .npy. load_percentiles() and
        DataValidator use the meta file to check for leakage and staleness.

        Args:
            path: Destination .npy path.
            split_seed: The 'seed' value of the split file the IDs came from.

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

        meta = {
            "participant_ids": list(self.percentiles_participant_ids),
            "n_participants": len(self.percentiles_participant_ids),
            "split_seed": split_seed,
            "n_windows": self.percentiles_n_windows,
            "quantiles": list(PERCENTILE_QUANTILES),
            "shape": list(self.percentiles.shape),
            "sha256": file_sha256(path),
        }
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
        percentiles) define left-closed bins:

            very low: v < c1,  low: c1 <= v < c2,  medium: c2 <= v < c3,
            high: c3 <= v < c4,  very high: v >= c4

        i.e. level index = number of cut points <= v
        (np.searchsorted(cuts, v, side="right")). A value exactly at a cut point
        therefore goes to the upper bin, as with np.digitize and pd.cut(right=False).
        For discrete features (peak/drop counts, the 0.1-Hz-spaced dominant
        frequency) several cut points can coincide; a value equal to tied cut
        points gets the highest of the tied levels, and the levels in between
        are never used for that feature. Values below the training minimum map
        to 'very low', values above the training maximum to 'very high'.

        Args:
            value: Feature value.
            feature_idx: Index of the feature (0..33).

        Returns:
            One of LEVELS.

        Raises:
            RuntimeError: If percentiles are not fitted or loaded.
            ValueError: If value is NaN.
        """
        if self.percentiles is None:
            raise RuntimeError(
                "Percentiles are not fitted or loaded; call fit_percentiles() on training "
                "features or load_percentiles() before writing captions."
            )
        if np.isnan(value):
            raise ValueError(f"Feature {feature_idx} is NaN; cannot assign a level.")
        cuts = self.percentiles[:, feature_idx]   # shape (4,)
        level_idx = int(np.searchsorted(cuts, value, side="right"))
        return self.LEVELS[level_idx]

    @classmethod
    def all_statements(cls) -> list[str]:
        """Enumerates the full statement vocabulary (34 * 5 + 3 = 173 statements).

        Order: for each numeric template (feature order), its 5 levels from
        'very low' to 'very high'; then the 3 event statements. This order
        defines the columns of features_to_indicators(). Returns a copy of the
        precomputed ALL_STATEMENTS.
        """
        return list(ALL_STATEMENTS)

    def _statement_indices(self, features: np.ndarray) -> list[int]:
        """Returns the all_statements() indices of the statements a window gets."""
        features = np.asarray(features)
        if features.shape != (N_NUMERIC_FEATURES + len(EVENT_STATEMENTS),):
            raise ValueError(f"Expected a (37,) feature vector, got {features.shape}")
        n_levels = len(self.LEVELS)
        indices = []
        for i, val in enumerate(features[:N_NUMERIC_FEATURES]):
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
        returns: list of statements: 34 level statements plus 0-3 event statements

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
            (173,) float32 0/1 vector; entry k is 1 iff all_statements()[k] is in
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
            (N, 34) int64 level indices into LEVELS; same left-closed rule as
            _value_to_level (number of cut points <= value).

        Raises:
            RuntimeError: If percentiles are not fitted or loaded.
            ValueError: If features is not (N, 37) or a numeric feature is NaN.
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
        numeric = features[:, :N_NUMERIC_FEATURES]
        if np.isnan(numeric).any():
            raise ValueError("Numeric features contain NaN; cannot assign levels.")
        # (N, 34, 1) >= (1, 34, 4) -> count the cut points <= value
        cuts = self.percentiles.T[None, :, :]
        return (numeric[:, :, None] >= cuts).sum(axis=2).astype(np.int64)

    def features_to_indicators_batch(self, features: np.ndarray) -> np.ndarray:
        """Vectorised features_to_indicators for many windows.

        Args:
            features: (N, 37) caption features.

        Returns:
            (N, 173) uint8 0/1 matrix in ALL_STATEMENTS column order; row n equals
            features_to_indicators(features[n]).
        """
        levels = self.features_to_levels_batch(features)
        n_windows = levels.shape[0]
        n_levels = len(LEVEL_NAMES)
        indicators = np.zeros((n_windows, len(ALL_STATEMENTS)), dtype=np.uint8)
        columns = np.arange(N_NUMERIC_FEATURES)[None, :] * n_levels + levels
        indicators[np.arange(n_windows)[:, None], columns] = 1
        offset = N_NUMERIC_FEATURES * n_levels
        indicators[:, offset:] = np.asarray(features)[:, N_NUMERIC_FEATURES:] > 0.5
        return indicators

    def compute_caption_features(self, window: np.ndarray) -> np.ndarray:
        """
        window: (300, 3) at 30 Hz
        returns: (37,) feature vector
        """
        x, y, z = window[:, 0], window[:, 1], window[:, 2]

        magnitude = np.sqrt(x**2 + y**2 + z**2) - 1.0
        pitch = np.arctan2(y, np.sqrt(x**2 + z**2))
        roll  = np.arctan2(-x, z)
        channels = [x, y, z, magnitude, pitch, roll]

        features = []
        features += self._statistical_features(channels)
        features += self._structural_features(channels, magnitude)
        features += self._event_features(magnitude, pitch)

        return np.array(features, dtype=np.float32)
