from dataclasses import dataclass, field
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import signal
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/

try:
    from caption_features import (
        FREQ_BAND_HZ, RHYTHM_FEATURES, ROLL_MEAN_BRANCH_DEG, features_finite_or_undefined, gravity,
        pitch_roll_deg,
    )
    from processed_cache import is_test_pid
    from data_processing import (
        NUMERIC_TEMPLATES,
        DataProcessing,
        assess_percentile_provenance,
        load_split,
        percentile_tie_report,
    )
    from feature_cache import load_or_compute_features
    from caption_leakage import (
        ALLOW_LIST,
        NEAR_MISSES,
        build_forbidden_words,
        find_label_word_hits,
        find_label_word_leaks,
    )
except ImportError:
    from src.caption_features import (
        FREQ_BAND_HZ, RHYTHM_FEATURES, ROLL_MEAN_BRANCH_DEG, features_finite_or_undefined, gravity,
        pitch_roll_deg,
    )
    from src.processed_cache import is_test_pid
    from src.data_processing import (
        NUMERIC_TEMPLATES,
        DataProcessing,
        assess_percentile_provenance,
        load_split,
        percentile_tie_report,
    )
    from src.feature_cache import load_or_compute_features
    from src.caption_leakage import (
        ALLOW_LIST,
        NEAR_MISSES,
        build_forbidden_words,
        find_label_word_hits,
        find_label_word_leaks,
    )


@dataclass
class WindowPropertyValidationResult:
    """Stores validation checks for an individual resampled sensor window."""

    shape_ok: bool
    dtype_ok: bool
    finite_ok: bool
    range_ok: bool
    label_ok: bool
    all_valid: bool


@dataclass
class WindowAlignmentValidationResult:
    """Windowing/label checks of one participant's cached windows.

    label_rule_agreement: share of windows whose benchmark label (y) equals the
    NaN-counting raw-annotation mode label (y_annomode). raw_* fields are None
    unless the cache was compared with an independent re-windowing of the raw
    CSV (pandas time resampling).
    """

    participant_id: str
    windows_inspected: int
    annotated_windows: int
    unannotated_windows: int
    label_rule_agreement: float
    mean_label_purity: float
    timestamps_ok: bool
    all_window_properties_passed: bool
    raw_windows_match: bool | None = None
    raw_labels_match: bool | None = None
    raw_signal_max_abs_diff: float | None = None


@dataclass
class AnnotationDictValidationResult:
    """Stores verification results for the annotation dictionary mapping."""

    dictionary_path: str
    total_raw_annotations: int
    all_expected_classes_present: bool
    missing_classes: list[str] = field(default_factory=list)
    raw_annotations_per_class: dict[str, int] = field(default_factory=dict)


@dataclass
class SplitValidationResult:
    """Stores verification results for participant splits and disjointness."""

    split_file: str
    counts: dict[str, int]
    counts_ok: dict[str, bool]
    is_disjoint: bool
    overlaps: dict[str, list[str]]
    total_participants: int
    all_files_exist: bool
    missing_files: list[str] = field(default_factory=list)


@dataclass
class ClassDistributionResult:
    """Stores activity class frequency and proportion metrics."""

    total_windows: int
    counts_per_class: dict[str, int] = field(default_factory=dict)
    percentages_per_class: dict[str, float] = field(default_factory=dict)
    zero_count_classes: list[str] = field(default_factory=list)


@dataclass
class SignalNumericalValidationResult:
    """Stores numerical health metrics for sensor channels and computed features."""

    total_windows_checked: int
    all_finite: bool
    channel_shapes_ok: bool
    pitch_bounds_ok: bool
    roll_bounds_ok: bool
    statistical_features_valid: bool
    structural_features_valid: bool
    event_features_binary: bool
    all_valid: bool


@dataclass
class PercentileProvenanceResult:
    """Stores the provenance check of fitted percentiles against the participant split."""

    meta_file: str
    meta_file_exists: bool
    split_seed_matches: bool
    pids_match_train_exactly: bool
    sha256_matches: bool = False
    meta_error: str | None = None
    missing_train_pids: list[str] = field(default_factory=list)
    extra_pids: list[str] = field(default_factory=list)
    duplicate_pids: list[str] = field(default_factory=list)
    leaked_validation_pids: list[str] = field(default_factory=list)
    leaked_test_pids: list[str] = field(default_factory=list)
    n_windows: int | None = None
    problems: list[str] = field(default_factory=list)
    no_val_or_test_leakage: bool = False


@dataclass
class PercentileLeakageValidationResult:
    """Stores verification metrics for feature percentiles and participant leakage.

    Ties between cut points are reported, not failed: tied_features maps a
    feature index to its template, cut points, unreachable levels and whether
    it is degenerate (all 4 cut points equal). Only degenerate features (or a
    failed provenance/shape/monotonicity check) make all_valid False.
    level_usage maps a feature index to the share of training windows in each
    of the 5 levels (informational).
    """

    percentiles_file_exists: bool
    shape_ok: bool
    is_monotonic: bool
    no_tied_cut_points: bool
    tied_features: dict[int, dict]
    degenerate_features: list[int]
    no_degenerate_features: bool
    train_participants_count: int
    no_val_or_test_leakage: bool
    provenance: PercentileProvenanceResult
    bin_balance_proportions: dict[str, float]
    level_usage: dict[int, list[float]]
    level_usage_n_windows: int
    all_valid: bool


@dataclass
class FeatureUnitTestResult:
    """Stores results of deterministic unit tests on synthetic signals."""

    stillness_test_passed: bool
    angle_change_test_passed: bool
    rhythmic_movement_test_passed: bool
    dimension_and_type_passed: bool
    all_passed: bool


@dataclass
class CaptionLabelWordValidationResult:
    """Stores the outcome of the label-word test over the caption statement vocabulary."""

    n_statements: int
    n_forbidden_stems: int
    leaks: list[tuple[str, str, str]] = field(default_factory=list)
    allow_listed_words: dict[str, str] = field(default_factory=dict)
    near_miss_words: dict[str, str] = field(default_factory=dict)
    passed: bool = False


class DataValidator:
    """Validates CAPTURE-24 data processing according to benchmark standards."""

    EXPECTED_SPLIT_COUNTS = {"train": 80, "validation": 20, "test": 51}
    EXPECTED_WINDOW_SHAPE = (300, 3)
    EXPECTED_DTYPE = np.float32

    def __init__(self, data_dir: str = "data/capture24", split_dir: str = "data/splits") -> None:
        """Initializes the validator with paths to raw data and splits.

        Args:
            data_dir: Path to directory containing participant CSVs and annotation dictionary.
            split_dir: Path to directory containing participant split files.
        """
        self.data_dir = Path(data_dir)
        self.split_dir = Path(split_dir)
        self.dp = DataProcessing(data_dir=data_dir, split_dir=split_dir)

    def validate_window_properties(
        self, window: np.ndarray, label: int
    ) -> WindowPropertyValidationResult:
        """Validates the structure and physical plausibility of a single resampled window.

        Args:
            window: Resampled accelerometer window array of shape (300, 3).
            label: Class index in ACTIVITY_CLASSES order, or -1 for unlabelled.

        Returns:
            WindowPropertyValidationResult indicating structural, numerical, and label checks.
        """
        shape_ok = tuple(window.shape) == self.EXPECTED_WINDOW_SHAPE
        dtype_ok = window.dtype == self.EXPECTED_DTYPE
        finite_ok = bool(np.all(np.isfinite(window)))
        range_ok = bool(np.all(np.abs(window) <= 16.0)) if finite_ok else False
        label_ok = int(label) in range(-1, len(self.dp.ACTIVITY_CLASSES))

        return WindowPropertyValidationResult(
            shape_ok=shape_ok,
            dtype_ok=dtype_ok,
            finite_ok=finite_ok,
            range_ok=range_ok,
            label_ok=label_ok,
            all_valid=shape_ok and dtype_ok and finite_ok and range_ok and label_ok,
        )

    def validate_windowing_alignment(
        self, participant_id: str, max_windows: int | None = None, compare_raw: bool = False
    ) -> WindowAlignmentValidationResult:
        """Checks one participant's cached windows (and optionally re-derives them from the CSV).

        Cache checks: X is (n, 300, 3) float32, finite and within +-16 g; labels
        are in -1..9; window starts are increasing multiples of 10 s after the
        first; purity is in (0, 1]. With compare_raw, the raw CSV is
        re-windowed by an independent pandas implementation (time resampling
        into 10-s bins from the first sample, exactly 1000 samples, no NaN;
        label = mode of mapped annotated samples) and window starts, labels and
        the 100 Hz -> 30 Hz signal are compared one by one with the cache.

        Args:
            participant_id: e.g. 'P001'. Test people are refused with compare_raw.
            max_windows: Inspect only the first max_windows cached windows (None = all).
            compare_raw: Re-read the raw CSV and compare (slow, ~10 s per person).

        Raises:
            FileNotFoundError: If the participant's cache does not exist.
            ValueError: If compare_raw is requested for a test participant.
        """
        if compare_raw and is_test_pid(participant_id):
            raise ValueError(f"Refusing to read test participant {participant_id}")
        ws = self.dp.load_processed(participant_id)
        n = len(ws) if max_windows is None else min(max_windows, len(ws))
        X, y, t = np.asarray(ws.X[:n]), np.asarray(ws.y[:n]), np.asarray(ws.t[:n])
        purity, y_alt = np.asarray(ws.purity[:n]), np.asarray(ws.y_annomode[:n])

        props_ok = (
            X.shape[1:] == self.EXPECTED_WINDOW_SHAPE
            and X.dtype == self.EXPECTED_DTYPE
            and bool(np.isfinite(X).all())
            and bool((np.abs(X) <= 16.0).all())
            and bool(np.isin(y, np.arange(-1, len(self.dp.ACTIVITY_CLASSES))).all())
            and bool(((purity > 0) & (purity <= 1)).all())
        )
        offsets = t - t[0] if n else t
        timestamps_ok = bool(np.all(np.diff(t) > 0) and np.all(offsets % 10_000_000_000 == 0))

        result = WindowAlignmentValidationResult(
            participant_id=participant_id,
            windows_inspected=n,
            annotated_windows=int((y >= 0).sum()),
            unannotated_windows=int((y < 0).sum()),
            label_rule_agreement=float((y == y_alt).mean()) if n else 0.0,
            mean_label_purity=float(purity.mean()) if n else 0.0,
            timestamps_ok=timestamps_ok,
            all_window_properties_passed=bool(props_ok and n > 0),
        )
        if compare_raw:
            ref_t, ref_y, ref_x = self.reference_windows(self.dp.load(participant_id))
            k = min(n, len(ref_t))
            result.raw_windows_match = bool(
                (len(ref_t) == len(ws) or max_windows is not None) and np.array_equal(ref_t[:k], t[:k])
            )
            result.raw_labels_match = bool(np.array_equal(ref_y[:k], y[:k]))
            result.raw_signal_max_abs_diff = float(np.abs(ref_x[:k] - X[:k]).max()) if k else None
        return result

    def reference_windows(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Independent (slow, pandas) re-implementation of the benchmark windowing.

        Returns:
            (window starts in ns, labels, (n, 300, 3) resampled windows).
        """
        frame = df.copy()
        frame["time"] = pd.to_datetime(frame["time"], format="%Y-%m-%d %H:%M:%S.%f")
        frame = frame.set_index("time").sort_index()
        mapped = frame["annotation"].astype("object").map(self.dp.map_label)
        frame["cls"] = mapped
        starts, labels, windows = [], [], []
        for start, group in frame.resample("10s", origin="start"):
            if len(group) != 1000 or group[["x", "y", "z"]].isna().any().any():
                continue
            classes = group["cls"].dropna()
            label = -1 if classes.empty else self.dp.ACTIVITY_CLASSES.index(sorted(classes.mode())[0])
            starts.append(start.as_unit("ns").value)
            labels.append(label)
            windows.append(group[["x", "y", "z"]].to_numpy(np.float64))
        if not windows:
            return np.zeros(0, np.int64), np.zeros(0, np.int8), np.zeros((0, 300, 3), np.float32)
        resampled = signal.resample_poly(np.stack(windows), 3, 10, axis=1, padtype="line")
        return np.asarray(starts, np.int64), np.asarray(labels, np.int8), resampled.astype(np.float32)

    def validate_annotation_dictionary(self) -> AnnotationDictValidationResult:
        """Validates that all expected activity classes are present in the dictionary.

        Returns:
            AnnotationDictValidationResult summarizing mapped classes and any missing classes.

        Raises:
            FileNotFoundError: If annotation-label-dictionary.csv cannot be located.
            KeyError: If the expected scheme column 'label:WillettsSpecific2018' is absent.
        """
        dict_path = self.data_dir / "annotation-label-dictionary.csv"
        if not dict_path.exists():
            raise FileNotFoundError(f"Annotation dictionary not found at {dict_path}")

        df = pd.read_csv(dict_path)
        col = "label:WillettsSpecific2018"
        if col not in df.columns:
            raise KeyError(f"Expected column '{col}' in dictionary, found: {df.columns.tolist()}")

        mapped_classes = set(df[col].dropna().unique())
        expected_classes = set(self.dp.ACTIVITY_CLASSES)
        missing_classes = sorted(expected_classes - mapped_classes)
        class_counts = df[col].value_counts().to_dict()

        return AnnotationDictValidationResult(
            dictionary_path=str(dict_path),
            total_raw_annotations=len(df),
            all_expected_classes_present=len(missing_classes) == 0,
            missing_classes=missing_classes,
            raw_annotations_per_class=class_counts,
        )

    def validate_splits(self) -> SplitValidationResult:
        """Validates participant split integrity and disjointness from capture24_split.json.

        Returns:
            SplitValidationResult with disjointness check, participant counts, and missing files.

        Raises:
            FileNotFoundError: If capture24_split.json is missing.
        """
        json_path = self.split_dir / "capture24_split.json"
        if not json_path.exists():
            raise FileNotFoundError(f"Split file not found at {json_path}")

        with open(json_path, "r", encoding="utf-8") as file:
            splits = json.load(file)

        train_set = set(splits.get("train", []))
        val_set = set(splits.get("validation", []))
        test_set = set(splits.get("test", []))

        counts_ok = {
            split: len(s) == self.EXPECTED_SPLIT_COUNTS[split]
            for split, s in [("train", train_set), ("validation", val_set), ("test", test_set)]
        }

        train_val_overlap = sorted(train_set & val_set)
        train_test_overlap = sorted(train_set & test_set)
        val_test_overlap = sorted(val_set & test_set)
        is_disjoint = not (train_val_overlap or train_test_overlap or val_test_overlap)

        all_pids = train_set | val_set | test_set
        missing_files = sorted(
            pid for pid in all_pids if not (self.data_dir / f"{pid}.csv.gz").exists()
        )

        return SplitValidationResult(
            split_file=str(json_path),
            counts={k: len(splits.get(k, [])) for k in ["train", "validation", "test"]},
            counts_ok=counts_ok,
            is_disjoint=is_disjoint,
            overlaps={
                "train_val": train_val_overlap,
                "train_test": train_test_overlap,
                "val_test": val_test_overlap,
            },
            total_participants=len(all_pids),
            all_files_exist=len(missing_files) == 0,
            missing_files=missing_files,
        )

    def validate_class_distribution(
        self, participant_ids: list[str], max_windows_per_pid: int | None = None
    ) -> ClassDistributionResult:
        """Computes labelled-window class frequencies across participants from the cache.

        Args:
            participant_ids: List of participant identifiers to process.
            max_windows_per_pid: Only count the first windows of each participant (None = all).
        """
        class_counts = {cls_name: 0 for cls_name in self.dp.ACTIVITY_CLASSES}
        for pid in participant_ids:
            labels = np.asarray(self.dp.load_processed(pid).y[:max_windows_per_pid])
            counts = np.bincount(labels[labels >= 0].astype(np.int64), minlength=len(class_counts))
            for name, count in zip(self.dp.ACTIVITY_CLASSES, counts):
                class_counts[name] += int(count)
        total = sum(class_counts.values())
        proportions = (
            {k: round(100 * v / total, 2) for k, v in class_counts.items()} if total else {}
        )
        return ClassDistributionResult(
            total_windows=total,
            counts_per_class=class_counts,
            percentages_per_class=proportions,
            zero_count_classes=sorted(k for k, v in class_counts.items() if v == 0),
        )

    def validate_signal_numerical_health(
        self, participant_ids: list[str], max_windows_per_pid: int | None = 2000
    ) -> SignalNumericalValidationResult:
        """Validates numerical integrity of derived channels and computed features (from the cache).

        Checks:
        - All resampled window values are finite; features are finite except the
          documented undefined groups (roll features, no-rhythm features), which
          are NaN all together or not at all.
        - Six derived channels (x, y, z, movement, pitch, roll) have shape (300,).
        - Gravity pitch (degrees) lies within [-90, 90].
        - Gravity roll (degrees) lies within [-180, 180]; the roll mean feature lies in
          [ROLL_MEAN_BRANCH_DEG, ROLL_MEAN_BRANCH_DEG + 360) and the roll min/max
          features (deviations from the circular mean) satisfy -180 <= min <= 0 <= max < 180.
        - The 20 linear statistical features (x, y, z, movement, pitch) satisfy
          min <= mean <= max and std >= 0; roll std >= 0.
        - Dominant frequency is NaN (no rhythm) or within the search band; power share in [0, 1];
          peak/drop counts are non-negative integers.
        - 3 event features are strictly binary (0.0 or 1.0).
        - Cached features equal a fresh batch computation on the inspected windows
          (NaN in the same places).

        Args:
            participant_ids: Participants to validate (their caches must exist).
            max_windows_per_pid: Windows per participant (None = all).
        """
        total_checked = 0
        all_finite = channel_shapes_ok = pitch_bounds_ok = roll_bounds_ok = True
        statistical_ok = structural_ok = events_binary = True

        for pid in participant_ids:
            X = np.asarray(self.dp.load_processed(pid).X[:max_windows_per_pid])
            feats = np.asarray(load_or_compute_features(pid, self.dp.processed_dir, write=False)[:max_windows_per_pid])
            total_checked += len(X)
            if not (np.isfinite(X).all() and features_finite_or_undefined(feats)):
                all_finite = False
            if X.shape[1:] != (300, 3):
                channel_shapes_ok = False
            pitch, roll = pitch_roll_deg(gravity(X))
            if pitch.shape[1:] != (300,) or roll.shape[1:] != (300,):
                channel_shapes_ok = False
            if np.any(pitch < -90.0) or np.any(pitch > 90.0):
                pitch_bounds_ok = False
            tol = 1e-3
            r_mean, r_std, r_min, r_max = feats[:, 20], feats[:, 21], feats[:, 22], feats[:, 23]
            if (
                np.any(roll < -180.0) or np.any(roll > 180.0)
                or np.any(r_mean < ROLL_MEAN_BRANCH_DEG - tol)
                or np.any(r_mean >= ROLL_MEAN_BRANCH_DEG + 360.0 + tol)
                or np.any(r_min < -180.0 - tol) or np.any(r_min > tol)
                or np.any(r_max < -tol) or np.any(r_max >= 180.0 + tol)
            ):
                roll_bounds_ok = False

            stats = feats[:, :20].reshape(-1, 5, 4)
            mean, std, low, high = stats[..., 0], stats[..., 1], stats[..., 2], stats[..., 3]
            if np.any(std < 0) or np.any(r_std < 0) or np.any(low > mean + tol) or np.any(mean > high + tol):
                statistical_ok = False
            counts = feats[:, 30:32]
            freq, share = feats[:, 32], feats[:, 33]
            band_ok = np.isnan(freq) | ((freq >= FREQ_BAND_HZ[0] - 1e-6) & (freq <= FREQ_BAND_HZ[1] + 1e-6))
            if (
                np.any(counts < 0) or np.any(counts != np.round(counts))
                or not band_ok.all() or np.any(share < 0) or np.any(share > 1 + 1e-5)
            ):
                structural_ok = False
            if not np.isin(feats[:, 34:], (0.0, 1.0)).all():
                events_binary = False
            fresh = self.dp.compute_caption_features_batch(X[:200])
            if not np.allclose(fresh, feats[:200], rtol=1e-5, atol=1e-5, equal_nan=True):
                statistical_ok = structural_ok = False

        all_valid = (
            all_finite and channel_shapes_ok and pitch_bounds_ok and roll_bounds_ok
            and statistical_ok and structural_ok and events_binary and total_checked > 0
        )
        return SignalNumericalValidationResult(
            total_windows_checked=total_checked,
            all_finite=all_finite,
            channel_shapes_ok=channel_shapes_ok,
            pitch_bounds_ok=pitch_bounds_ok,
            roll_bounds_ok=roll_bounds_ok,
            statistical_features_valid=statistical_ok,
            structural_features_valid=structural_ok,
            event_features_binary=events_binary,
            all_valid=all_valid,
        )

    def validate_percentile_provenance(
        self, percentiles_path: str = "data/splits/feature_percentiles.npy"
    ) -> PercentileProvenanceResult:
        """Checks that percentiles were fitted on exactly the training participants.

        Reads the provenance file written by DataProcessing.save_percentiles()
        (`<stem>.meta.json` next to the .npy). The check passes only if the meta
        file exists and is well formed, its sha256 matches the .npy bytes, its
        participant IDs equal the split file's 'train' list exactly (no
        duplicates, no validation or test people) and its split seed equals the
        split file's seed. A missing or malformed meta file fails the check
        (it never raises), because the provenance is then unknown.

        Args:
            percentiles_path: Path to the saved feature_percentiles.npy file.

        Returns:
            PercentileProvenanceResult describing any mismatch or leakage.

        Raises:
            FileNotFoundError: If the split file does not exist.
        """
        split = load_split(self.split_dir / "capture24_split.json")
        a = assess_percentile_provenance(percentiles_path, split)
        return PercentileProvenanceResult(
            meta_file=a["meta_file"],
            meta_file_exists=a["meta_file_exists"],
            split_seed_matches=a["split_seed_matches"],
            pids_match_train_exactly=a["pids_match_train_exactly"],
            sha256_matches=a["sha256_matches"],
            meta_error=a["meta_error"],
            missing_train_pids=a["missing_train_pids"],
            extra_pids=a["extra_pids"],
            duplicate_pids=a["duplicate_pids"],
            leaked_validation_pids=a["leaked_validation_pids"],
            leaked_test_pids=a["leaked_test_pids"],
            n_windows=a["n_windows"],
            problems=a["problems"],
            no_val_or_test_leakage=a["ok"],
        )

    def training_features(
        self, pids: list[str], max_windows_per_pid: int | None = None
    ) -> np.ndarray:
        """(N, 37) caption features of the given TRAINING people from the caches.

        Raises:
            ValueError: If a PID is not in the split's training list.
        """
        split = load_split(self.split_dir / "capture24_split.json")
        stray = sorted(set(pids) - set(split["train"]))
        if stray:
            raise ValueError(f"Training-window checks must use training participants only, got {stray}")
        parts = []
        for pid in pids:
            feats = load_or_compute_features(pid, self.dp.processed_dir, write=False)
            parts.append(np.asarray(feats[:max_windows_per_pid] if max_windows_per_pid else feats))
        return np.concatenate(parts) if parts else np.zeros((0, 37), np.float32)

    def validate_percentile_leakage_and_balance(
        self,
        percentiles_path: str = "data/splits/feature_percentiles.npy",
        sample_train_pids: list[str] | None = None,
        max_windows_per_pid: int | None = None,
        check_level_usage: bool = True,
    ) -> PercentileLeakageValidationResult:
        """Validates feature percentiles: shape, monotonicity, ties, leakage, level usage.

        Args:
            percentiles_path: Path to the saved feature_percentiles.npy file.
            sample_train_pids: Training participants for the level-usage report
                (default: all training people).
            max_windows_per_pid: Optional cap on windows per participant.
            check_level_usage: If False, skip the (cache-reading) level-usage report.

        Returns:
            PercentileLeakageValidationResult. all_valid requires shape (4, 34),
            non-decreasing cut points, no degenerate feature (all 4 cut points
            equal), exact training provenance and 80 training people. Ties that
            only make some levels unreachable are reported, not failed.

        Raises:
            FileNotFoundError: If the percentiles file or split file does not exist.
        """
        perc_file = Path(percentiles_path)
        if not perc_file.exists():
            raise FileNotFoundError(f"Percentiles file not found at {perc_file}")

        percentiles = np.load(perc_file)
        shape_ok = percentiles.shape == (4, 34)
        is_monotonic = bool(np.all(np.diff(percentiles, axis=0) >= -1e-7))

        tied_features = percentile_tie_report(percentiles) if shape_ok else {}
        degenerate = sorted(idx for idx, info in tied_features.items() if info["degenerate"])

        split = load_split(self.split_dir / "capture24_split.json")
        train_pids = set(split["train"])
        provenance = self.validate_percentile_provenance(percentiles_path)

        bin_proportions: dict[str, float] = {}
        level_usage: dict[int, list[float]] = {}
        n_eval = 0
        if check_level_usage and shape_ok and is_monotonic:
            eval_pids = sample_train_pids or sorted(train_pids)
            feats = self.training_features(eval_pids, max_windows_per_pid)
            n_eval = int(feats.shape[0])
            if n_eval:
                self.dp.percentiles = percentiles
                levels = self.dp.features_to_levels_batch(feats)
                # undefined values (level -1) are left out: shares are of the defined windows
                counts = np.stack([np.bincount(levels[:, i][levels[:, i] >= 0], minlength=5) for i in range(34)])
                shares = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
                level_usage = {i: [round(float(v), 4) for v in shares[i]] for i in range(34)}
                overall = counts.sum(axis=0) / counts.sum()
                bin_proportions = {
                    level: round(float(100 * v), 2) for level, v in zip(self.dp.LEVELS, overall)
                }

        all_valid = (
            shape_ok
            and is_monotonic
            and not degenerate
            and provenance.no_val_or_test_leakage
            and len(train_pids) == self.EXPECTED_SPLIT_COUNTS["train"]
        )

        return PercentileLeakageValidationResult(
            percentiles_file_exists=True,
            shape_ok=shape_ok,
            is_monotonic=is_monotonic,
            no_tied_cut_points=shape_ok and not tied_features,
            tied_features=tied_features,
            degenerate_features=degenerate,
            no_degenerate_features=not degenerate,
            train_participants_count=len(train_pids),
            no_val_or_test_leakage=provenance.no_val_or_test_leakage,
            provenance=provenance,
            bin_balance_proportions=bin_proportions,
            level_usage=level_usage,
            level_usage_n_windows=n_eval,
            all_valid=all_valid,
        )

    def validate_feature_unit_tests(self) -> FeatureUnitTestResult:
        """Runs deterministic verification of feature extraction using synthesized physical signals.

        Tests:
        1. Stillness test: Constant 1g signal along z-axis. Must produce still_event = 1.0,
           rhythmic_event = 0.0, and zero acceleration magnitude variability.
        2. Angle change test: Abrupt 90-degree wrist orientation shift midway through window.
           Must produce angle_change_event = 1.0.
        3. Rhythmic movement test: Synthesized 1.5 Hz sine wave on magnitude. Must produce
           rhythmic_event = 1.0, dominant frequency within [1.4, 1.6] Hz, and power share > 0.3.
        4. Dimensionality and data type test: Feature output must be shape (37,), float32,
           finite except the documented undefined values: the still window has no
           dominant rhythm, so exactly its dominant frequency and power share are NaN.

        Returns:
            FeatureUnitTestResult indicating pass/fail status for each synthetic signal test.
        """
        # Test 1: Stillness
        still_window = np.zeros(self.EXPECTED_WINDOW_SHAPE, dtype=np.float32)
        still_window[:, 2] = 1.0
        still_feats = self.dp.compute_caption_features(still_window)
        stillness_passed = (
            still_feats[34] == 1.0  # still event
            and still_feats[36] == 0.0  # not rhythmic
            and np.isclose(still_feats[13], 0.0, atol=1e-5)  # variability of acceleration magnitude
        )

        # Test 2: Angle change
        angle_window = np.zeros(self.EXPECTED_WINDOW_SHAPE, dtype=np.float32)
        angle_window[:150, 2] = 1.0
        angle_window[150:, 1] = 1.0
        angle_feats = self.dp.compute_caption_features(angle_window)
        angle_change_passed = angle_feats[35] == 1.0

        # Test 3: Rhythmic movement (biased 1.5 Hz sine wave on z-axis)
        time_series = np.arange(300) / 30.0
        rhythmic_window = np.zeros(self.EXPECTED_WINDOW_SHAPE, dtype=np.float32)
        rhythmic_window[:, 2] = (1.0 + 0.5 * np.sin(2 * np.pi * 1.5 * time_series)).astype(
            np.float32
        )
        rhythmic_feats = self.dp.compute_caption_features(rhythmic_window)
        rhythmic_passed = (
            rhythmic_feats[36] == 1.0
            and 1.4 <= rhythmic_feats[32] <= 1.6
            and rhythmic_feats[33] > 0.3
        )

        # Test 4: Dimension and Type
        rhythm_cols = list(RHYTHM_FEATURES)
        dim_type_passed = (
            still_feats.shape == (37,)
            and still_feats.dtype == np.float32
            and bool(np.isnan(still_feats[rhythm_cols]).all())
            and bool(np.all(np.isfinite(np.delete(still_feats, rhythm_cols))))
            and bool(np.all(np.isfinite(rhythmic_feats)))
        )

        all_passed = (
            stillness_passed and angle_change_passed and rhythmic_passed and dim_type_passed
        )

        return FeatureUnitTestResult(
            stillness_test_passed=stillness_passed,
            angle_change_test_passed=angle_change_passed,
            rhythmic_movement_test_passed=rhythmic_passed,
            dimension_and_type_passed=dim_type_passed,
            all_passed=all_passed,
        )

    def validate_caption_label_words(
        self, extra_texts: list[str] | None = None
    ) -> CaptionLabelWordValidationResult:
        """Runs the label-word test on every possible caption statement.

        Every statement in DataProcessing.all_statements() (plus any extra
        headings or prompts) is compared by word stem with the class names of all
        six label schemes, the content words of the annotation strings and the
        hand-listed synonyms/time words (see caption_leakage.py).

        Args:
            extra_texts: Additional headings, codes or prompts to check.

        Returns:
            CaptionLabelWordValidationResult; passed is True iff there are no
            leaks outside the justified allow-list.

        Raises:
            FileNotFoundError: If annotation-label-dictionary.csv cannot be located.
        """
        texts = self.dp.all_statements() + list(extra_texts or [])
        forbidden = build_forbidden_words(self.data_dir / "annotation-label-dictionary.csv")
        leaks = find_label_word_leaks(texts, forbidden=forbidden)
        hit_words = {word for _, word, _ in find_label_word_hits(texts, forbidden)}
        allowed_used = {
            word: justification for word, justification in ALLOW_LIST.items() if word in hit_words
        }
        near_used = {
            word: justification for word, justification in NEAR_MISSES.items() if word in hit_words
        }
        return CaptionLabelWordValidationResult(
            n_statements=len(texts),
            n_forbidden_stems=len(forbidden),
            leaks=leaks,
            allow_listed_words=allowed_used,
            near_miss_words=near_used,
            passed=len(leaks) == 0,
        )

    def run_step1(
        self, sample_pids: list[str] = ["P001", "P002"], compare_raw: bool = True
    ) -> dict[str, WindowAlignmentValidationResult]:
        """Runs Step 1: windowing and labels of the cache, compared with the raw CSV.

        Args:
            sample_pids: Development participants to inspect (all their windows).
            compare_raw: Re-window the raw CSV independently and compare.
        """
        results: dict[str, WindowAlignmentValidationResult] = {}
        for pid in sample_pids:
            res = self.validate_windowing_alignment(pid, max_windows=None, compare_raw=compare_raw)
            results[pid] = res
            print(
                f"[{pid}] Windows: {res.windows_inspected} ({res.annotated_windows} labelled, "
                f"{res.unannotated_windows} unlabelled) | Label-rule agreement (benchmark vs "
                f"NaN-counting mode): {res.label_rule_agreement * 100:.2f}% | Mean purity: "
                f"{res.mean_label_purity * 100:.2f}% | Timestamps OK: {res.timestamps_ok} | "
                f"Properties valid: {res.all_window_properties_passed} | Raw re-windowing: windows "
                f"match {res.raw_windows_match}, labels match {res.raw_labels_match}, max |dx| "
                f"{res.raw_signal_max_abs_diff}"
            )
        return results

    def run_step2(self) -> tuple[AnnotationDictValidationResult, SplitValidationResult]:
        """Runs Step 2: Label Integrity and Split Validation.

        Returns:
            Tuple of AnnotationDictValidationResult and SplitValidationResult.
        """
        dict_res = self.validate_annotation_dictionary()
        print(f"Annotation Dict: All 10 classes present: {dict_res.all_expected_classes_present}")
        if not dict_res.all_expected_classes_present:
            print(f"  Missing: {dict_res.missing_classes}")

        split_res = self.validate_splits()
        print(
            f"Splits: Disjoint: {split_res.is_disjoint} | "
            f"Counts: {split_res.counts} | All files exist: {split_res.all_files_exist}"
        )

        return dict_res, split_res

    def run_step3(
        self, sample_pids: list[str] = ["P001", "P002"]
    ) -> SignalNumericalValidationResult:
        """Runs Step 3: Numerical Health and Signal Checks.

        Args:
            sample_pids: List of participant IDs to inspect.

        Returns:
            SignalNumericalValidationResult with check outcomes.
        """
        res = self.validate_signal_numerical_health(sample_pids, max_windows_per_pid=2000)
        print(
            f"Signal & Feature Numerical Health: Valid: {res.all_valid} | "
            f"Finite: {res.all_finite} | Stats Valid: {res.statistical_features_valid} | "
            f"Structural Valid: {res.structural_features_valid} | Events Binary: {res.event_features_binary}"
        )
        return res

    def run_step4(
        self, percentiles_path: str = "data/splits/feature_percentiles.npy"
    ) -> PercentileLeakageValidationResult:
        """Runs Step 4: Leakage Prevention, ties and level usage of the percentiles.

        Args:
            percentiles_path: Path to saved feature percentiles array.

        Returns:
            PercentileLeakageValidationResult with leakage check, tie report and level usage.
        """
        res = self.validate_percentile_leakage_and_balance(percentiles_path)
        print(
            f"Percentile & Leakage: Valid: {res.all_valid} | Shape (4, 34): {res.shape_ok} | "
            f"Monotonic: {res.is_monotonic} | No Val/Test Leakage: {res.no_val_or_test_leakage} | "
            f"Degenerate features: {res.degenerate_features} | "
            f"Overall level shares (%): {res.bin_balance_proportions}"
        )
        if res.tied_features:
            print(f"  Tied cut points in {len(res.tied_features)} features (reported, not failed):")
            for idx, info in res.tied_features.items():
                cuts = ", ".join(f"{c:.4g}" for c in info["cuts"])
                flag = " DEGENERATE" if info["degenerate"] else ""
                print(f"    [{idx}] {info['template']} cuts ({cuts}); unreachable: {info['unreachable']}{flag}")
        if res.level_usage:
            print(f"  Level usage on {res.level_usage_n_windows} training windows "
                  "(very low / low / medium / high / very high):")
            for idx, shares in res.level_usage.items():
                text = " / ".join(f"{100 * v:5.1f}" for v in shares)
                print(f"    [{idx:2d}] {text}  {NUMERIC_TEMPLATES[idx].format(level='...')}")
        prov = res.provenance
        if not prov.meta_file_exists:
            print(f"  Provenance file missing ({prov.meta_file}): percentiles are of unknown origin; refit with src/scripts/fit_percentiles.py.")
        elif not prov.no_val_or_test_leakage:
            print("  Provenance problems: " + "; ".join(prov.problems))
        return res

    def run_step5(self) -> FeatureUnitTestResult:
        """Runs Step 5: Deterministic Unit Tests for Feature Functions.

        Returns:
            FeatureUnitTestResult with pass/fail status for synthetic physical signals.
        """
        res = self.validate_feature_unit_tests()
        print(
            f"Feature Unit Tests: All Passed: {res.all_passed} | Stillness: {res.stillness_test_passed} | "
            f"Angle Change: {res.angle_change_test_passed} | Rhythmic: {res.rhythmic_movement_test_passed} | "
            f"Dimensions: {res.dimension_and_type_passed}"
        )
        return res

    def run_step6(self) -> CaptionLabelWordValidationResult:
        """Runs Step 6: Label-word test on the caption statement vocabulary.

        Returns:
            CaptionLabelWordValidationResult with any leaking statements.
        """
        res = self.validate_caption_label_words()
        print(
            f"Caption Label Words: Passed: {res.passed} | Statements: {res.n_statements} | "
            f"Forbidden stems: {res.n_forbidden_stems} | "
            f"Allow-listed: {sorted(res.allow_listed_words)} | "
            f"Near-misses: {sorted(res.near_miss_words)}"
        )
        for statement, word, matched in res.leaks:
            print(f"  Leak: '{word}' in \"{statement}\" matches {matched}")
        return res

    def run_all(self, sample_pids: list[str] = ["P001", "P002"]) -> bool:
        """Runs all 6 validation steps sequentially and returns overall pass status.

        Args:
            sample_pids: List of sample participant IDs for Steps 1 and 3.

        Returns:
            True if all validation steps passed, False otherwise.
        """
        print("Running full CAPTURE-24 data processing validation...")
        s1 = self.run_step1(sample_pids)
        s2_dict, s2_split = self.run_step2()
        s3 = self.run_step3(sample_pids)
        s4 = self.run_step4()
        s5 = self.run_step5()
        s6 = self.run_step6()

        step1_ok = all(
            r.all_window_properties_passed and r.timestamps_ok
            and r.raw_windows_match is not False and r.raw_labels_match is not False
            for r in s1.values()
        )
        step2_ok = s2_dict.all_expected_classes_present and s2_split.is_disjoint
        step3_ok = s3.all_valid
        step4_ok = s4.all_valid
        step5_ok = s5.all_passed
        step6_ok = s6.passed

        all_ok = step1_ok and step2_ok and step3_ok and step4_ok and step5_ok and step6_ok
        print(f"\nOverall Validation Status: {'PASSED' if all_ok else 'FAILED'}")
        return all_ok


if __name__ == "__main__":
    validator = DataValidator()
    validator.run_all(sample_pids=["P001", "P002"])
