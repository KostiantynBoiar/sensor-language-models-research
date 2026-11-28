# Fits the caption-level percentiles on the training participants only.
from pathlib import Path
import numpy as np
from data_processing import DataProcessing

PERCENTILES_PATH = Path("data/splits/feature_percentiles.npy")


def main() -> None:
    dp = DataProcessing(
        data_dir="data/capture24",
        split_dir="data/splits",
    )

    # Training people come from the split file; P001-P100 also contains the
    # 20 validation people, which must not influence the cut points.
    split = dp.load_split()
    train_pids = split["train"]

    all_features = []
    for pid in train_pids:
        print(f"Processing {pid}...")
        df = dp.load(pid)
        windows = dp.extract_windows(df)
        for window, _ in windows:
            feats = dp.compute_caption_features(window)
            all_features.append(feats)

    train_features = np.stack(all_features)
    print(f"Collected {train_features.shape[0]} windows from {len(train_pids)} training participants")

    dp.fit_percentiles(train_features, train_pids)

    # Save so you don't have to recompute every time (plus provenance meta file)
    meta_path = dp.save_percentiles(PERCENTILES_PATH, split_seed=split["seed"])
    print(f"Saved percentiles to {PERCENTILES_PATH} (provenance: {meta_path})")


if __name__ == "__main__":
    main()
