import json
from pathlib import Path
import pandas as pd
import numpy as np
from scipy import signal
from tqdm import tqdm

SPLIT_FILENAME = "capture24_split.json"
PERCENTILE_QUANTILES = (20, 40, 60, 80)
N_NUMERIC_FEATURES = 34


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


class DataProcessing:
    ACTIVITY_CLASSES = [
        "sleep", "sitting", "standing", "household-chores",
        "manual-work", "walking", "mixed-activity",
        "vehicle", "sports", "bicycling",
    ]
    LEVELS = ["very low", "low", "medium", "high", "very high"]

    def __init__(self, data_dir, split_dir):
        self.data_dir = Path(data_dir)
        self.split_dir = Path(split_dir)
        self.ann_dict = self._load_annotation_dict()
        # (4, 34) cut points; None until fit_percentiles() or load_percentiles().
        self.percentiles: np.ndarray | None = None
        self.percentiles_n_windows: int | None = None
        self.percentiles_meta: dict | None = None

    def load_split(self) -> dict:
        """Loads train/validation/test participant lists from split_dir.

        Returns:
            Dictionary with 'seed', 'train', 'validation' and 'test' (see load_split()).
        """
        return load_split(self.split_dir / SPLIT_FILENAME)

    def _load_annotation_dict(self):
        path = self.data_dir / "annotation-label-dictionary.csv"
        df = pd.read_csv(path)
        return df.set_index("annotation")

    def load(self, participant_id: str):
        path = self.data_dir / f"{participant_id}.csv.gz"
        df = pd.read_csv(
            path,
            compression="gzip",
            dtype={"annotation": "str"},   # fixes the warning
            low_memory=False,
        )
        return df

    def resample_window(self, xyz_100hz: np.ndarray) -> np.ndarray:
            """
            Resample one window from 100 Hz → 30 Hz.
            Input:  (1000, 3)
            Output: (300, 3)
            """
            # Simple anti-alias + resample
            target_len = 300
            xyz_30hz = signal.resample(xyz_100hz, target_len, axis=0)
            return xyz_30hz.astype(np.float32)

    def map_label(self, raw_annotation: str):
        """Turn a raw annotation string into one of the 10 classes (or None)."""
        try:
            # You may need to adjust the column name after inspecting the file once
            mapped = self.ann_dict.loc[raw_annotation].iloc[0]
            if mapped in self.ACTIVITY_CLASSES:
                return mapped
        except KeyError:
            pass
        return None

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

    def fit_percentiles(self, train_features: np.ndarray) -> np.ndarray:
        """Fits the level cut points on training-people windows.

        Must only be called with windows from the training split (see
        load_split()['train']); validation and test people must not be included.

        Args:
            train_features: (N, 37) caption features (only the first 34 numeric
                columns are used).

        Returns:
            (4, 34) array of the 20th, 40th, 60th and 80th percentiles; also
            stored in self.percentiles.

        Raises:
            ValueError: If train_features is not 2-D with at least 34 columns, is
                empty, or contains non-finite values.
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

        self.percentiles = np.percentile(numeric, PERCENTILE_QUANTILES, axis=0)
        self.percentiles_n_windows = int(train_features.shape[0])
        self.percentiles_meta = None
        return self.percentiles

    def save_percentiles(
        self, path: str | Path, participant_ids: list[str], split_seed: int
    ) -> Path:
        """Saves fitted percentiles plus a provenance file next to them.

        Writes `path` (.npy, shape (4, 34)) and `<stem>.meta.json` containing the
        exact participant IDs whose windows were used, the split seed and the
        number of windows. DataValidator uses the meta file to check for leakage.

        Args:
            path: Destination .npy path.
            participant_ids: Participant IDs whose windows were passed to fit_percentiles().
            split_seed: The 'seed' value of the split file the IDs came from.

        Returns:
            Path of the written meta file.

        Raises:
            RuntimeError: If percentiles have not been fitted.
        """
        if self.percentiles is None:
            raise RuntimeError("Percentiles are not fitted; call fit_percentiles() first.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, self.percentiles)

        meta = {
            "participant_ids": sorted(participant_ids),
            "n_participants": len(set(participant_ids)),
            "split_seed": split_seed,
            "n_windows": self.percentiles_n_windows,
            "quantiles": list(PERCENTILE_QUANTILES),
            "shape": list(self.percentiles.shape),
        }
        meta_path = percentile_meta_path(path)
        with open(meta_path, "w", encoding="utf-8") as file:
            json.dump(meta, file, indent=4)
        self.percentiles_meta = meta
        return meta_path

    def load_percentiles(self, path: str | Path) -> np.ndarray:
        """Loads saved percentiles (and their provenance file, if present).

        Args:
            path: Path to a .npy file written by save_percentiles().

        Returns:
            (4, 34) percentile array; also stored in self.percentiles. The meta
            file contents (or None if it is missing) are stored in
            self.percentiles_meta.

        Raises:
            FileNotFoundError: If the .npy file does not exist.
            ValueError: If the array is not (4, 34) or its rows are not non-decreasing.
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

        meta_path = percentile_meta_path(path)
        meta = None
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as file:
                meta = json.load(file)

        self.percentiles = percentiles
        self.percentiles_meta = meta
        self.percentiles_n_windows = meta.get("n_windows") if meta else None
        return percentiles

    def _value_to_level(self, value: float, feature_idx: int) -> str:
        cuts = self.percentiles[:, feature_idx]   # shape (4,)
        level_idx = np.searchsorted(cuts, value)
        return self.LEVELS[level_idx]

    def features_to_statements(self, features: np.ndarray) -> list[str]:
        """
        Convert the 37 caption features into a list of statements.
        features: (37,) array
        returns: list of statements (roughly 35)
        """

        # Templates for the 34 numeric features
        # Order matches the order we computed them:
        # 24 statistical (mean/std/min/max × 6 channels) + 10 structural
        templates = [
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
        ]

        statements = []

        # 34 numeric features → 5 levels (crude binning for now)
        numeric = features[:34]
        for i, val in enumerate(numeric):
            # Simple mapping into 0–4; replace with real percentiles later
            level_idx = int(np.clip(np.round(val * 2 + 2), 0, 4))
            statements.append(templates[i].format(level=self.LEVELS[level_idx]))

        # 3 events (binary)
        if features[34] > 0.5:
            statements.append("There is a still period.")
        if features[35] > 0.5:
            statements.append("There is a large change in wrist angle.")
        if features[36] > 0.5:
            statements.append("There is sustained rhythmic movement.")

        return statements
    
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

    def extract_windows(self, df, window_sec=10, fs=100):
        """
        Very simple window extractor.
        Returns list of (window_array, label) pairs.
        """
        window_len = window_sec * fs
        n_windows = (len(df) - window_len) // window_len + 1
        windows = []

        for start in tqdm(range(0, len(df) - window_len + 1, window_len), total=n_windows, desc="Extracting windows"):
            chunk = df.iloc[start:start + window_len]
            label = self.map_label(chunk["annotation"].iloc[0])  # majority later if needed
            if label is None:
                continue
            xyz_100hz = chunk[["x", "y", "z"]].values.astype(np.float32)
            xyz_30hz = self.resample_window(xyz_100hz=xyz_100hz)
            
            windows.append((xyz_30hz, label))

            
        return windows
