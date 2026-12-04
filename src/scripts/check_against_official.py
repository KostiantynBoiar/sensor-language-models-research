"""Independent check of our windows against the OFFICIAL CAPTURE-24 windowing.

Runs the official ``prepare_data.load_data`` + ``prepare_data.make_windows``
(github.com/OxWearables/capture24, unchanged, from third_party/capture24/; see
src/official_benchmark.py) on a few DEVELOPMENT people with the benchmark's
settings (10-s windows, 100 Hz, WillettsSpecific2018) and compares them to our
cache data/processed/<PID>/:

* the official windows are the benchmark's labelled windows, so they are
  compared with our windows that have a label (y >= 0): count, window start
  times (exact, in ns) and WillettsSpecific2018 labels (exact);
* as an extra, the official 100 Hz window samples are resampled with our
  30 Hz resampler and compared with our cached X (max abs difference; this
  part reuses our resampler and only checks that the same samples were cut).

With --features, also the feature bit-identity check behind the benchmark
reproduction: the official features.extract_features(xyz, sample_rate=100),
unchanged, is applied (a) to the official windows' 100 Hz samples and (b) to
OUR labelled windows cut from the raw file exactly as the benchmark
reproduction cuts them (benchmark_reproduction.benchmark_inputs: float32
samples [t, t + 10 s) of our window starts). The two (n, 32) feature matrices
must be identical bit for bit (NaN in the same places). Development people
only.

None of our windowing or label code is used for the official side, unlike the
"raw re-windowing" step of src/scripts/data_validation.py. The official code cannot
label windows without any annotation (it skips them), so our unlabelled
windows are counted but not checked.

Test people P101-P151 are refused.

Usage (repository root):

    ./venv/bin/python src/scripts/check_against_official.py
    ./venv/bin/python src/scripts/check_against_official.py --pids P003 P077 P027 --out results/official_windowing_check.json
    ./venv/bin/python src/scripts/check_against_official.py --pids P003 --features --out results/official_feature_check.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import official_benchmark as ob
import processed_cache as pc
import windowing as W
from processed_cache import check_pids

DEFAULT_PIDS = ("P003", "P077", "P027")
X_TOLERANCE = 1e-5   # official samples are float32, our cache was resampled from float64
OFFICIAL_SCHEME = W.LABEL_SCHEME.removeprefix("label:")
OFFICIAL_INTENSITY = W.INTENSITY_SCHEME.removeprefix("label:")


def official_windows(pid: str, data_dir: str | Path, official: ob.OfficialCode) -> dict:
    """Official benchmark windows of one participant.

    Returns:
        {"t": (n,) int64 ns window starts, "label": (n,) object class names,
         "X": (n, 1000, 3) float32 at 100 Hz}.

    Raises:
        TestParticipantError: For test people P101-P151 (development people only).
    """
    check_pids([pid], include_test=False)
    data_dir = Path(data_dir)
    anno_df = pd.read_csv(data_dir / "annotation-label-dictionary.csv", index_col="annotation", dtype=str)
    data = official.prepare_data.load_data(data_dir / f"{pid}.csv.gz")
    X, _y_anno, y_cols, T = official.prepare_data.make_windows(
        data, anno_df, [OFFICIAL_SCHEME, OFFICIAL_INTENSITY], winsec=W.WINDOW_SEC, sample_rate=W.FS_RAW
    )
    t_ns = np.asarray(T).astype("datetime64[ns]").astype(np.int64)
    return {
        "t": t_ns,
        "label": np.asarray(y_cols[OFFICIAL_SCHEME], dtype=object),
        "intensity": np.asarray(y_cols[OFFICIAL_INTENSITY], dtype=object),
        "X": X,
    }


def compare_features(pid: str, data_dir: str | Path, official: ob.OfficialCode, off: dict) -> dict:
    """Official features of the official windows vs of our windows as the benchmark
    reproduction cuts them; bit-identical required. Development people only."""
    try:
        import benchmark_reproduction as br                 # run as a script from src/scripts
    except ImportError:
        from scripts import benchmark_reproduction as br    # imported from src (tests)

    check_pids([pid], include_test=False)
    br._OFFICIAL = official
    ours = br.benchmark_inputs(pid, str(data_dir), include_test=False)
    official_feats = pd.DataFrame(
        [official.features.extract_features(x, sample_rate=W.FS_RAW) for x in off["X"]]
    )
    same_names = list(official_feats.columns) == list(ours["feature_names"])
    a, b = official_feats.to_numpy(np.float64), ours["features"]
    same_shape = a.shape == b.shape
    same_times = off["t"].shape == ours["t"].shape and bool(np.array_equal(off["t"], ours["t"]))
    identical = same_names and same_shape and same_times and bool(np.array_equal(a, b, equal_nan=True))
    finite = np.isfinite(a) & np.isfinite(b) if same_shape else None
    return {
        "n_windows": int(a.shape[0]),
        "n_features": int(a.shape[1]) if a.ndim == 2 else None,
        "feature_names_identical": same_names,
        "window_starts_identical": same_times,
        "bit_identical": identical,
        "n_rows_differing": int((~((a == b) | (np.isnan(a) & np.isnan(b)))).any(axis=1).sum()) if same_shape else None,
        "max_abs_diff": float(np.abs(a - b)[finite].max()) if same_shape and finite.any() else None,
    }


def compare_participant(pid: str, data_dir: str | Path, processed_dir: str | Path,
                        official: ob.OfficialCode, check_features: bool = False) -> dict:
    """Compares the official windows of pid with our cache (and, with
    check_features, the official features of both windowings). Returns a result dict.

    Raises:
        TestParticipantError: For test people P101-P151 (development people only).
    """
    check_pids([pid], include_test=False)
    start = time.time()
    off = official_windows(pid, data_dir, official)
    # check_params=False: the content is what is checked; a stale params hash is reported
    ours = pc.load_processed(pid, processed_dir, mmap=True, check_params=False)
    cache_hash = (pc.read_pid_meta(pid, processed_dir) or {}).get("params_hash")
    labelled = np.asarray(ours.y) >= 0
    our_t = np.asarray(ours.t)[labelled]
    our_label = np.asarray(W.ACTIVITY_CLASSES, dtype=object)[np.asarray(ours.y)[labelled].astype(np.int64)]

    only_official = np.setdiff1d(off["t"], our_t)
    only_ours = np.setdiff1d(our_t, off["t"])
    same_times = off["t"].shape == our_t.shape and bool(np.array_equal(off["t"], our_t))

    result = {
        "pid": pid,
        "cache_params_hash": cache_hash,
        "cache_up_to_date": cache_hash == pc.params_hash(),
        "n_official_windows": int(off["t"].size),
        "n_our_labelled_windows": int(our_t.size),
        "n_our_windows_total": int(len(ours)),
        "n_our_unlabelled_windows_not_checkable": int((~labelled).sum()),
        "n_start_times_only_official": int(only_official.size),
        "n_start_times_only_ours": int(only_ours.size),
        "start_times_identical": same_times,
        "n_label_mismatches": None,
        "n_walmsley_label_mismatches": None,
        "labels_identical": False,
        "max_abs_diff_X_30hz": None,
        "seconds": None,
    }
    if same_times:
        mismatch = off["label"] != our_label
        result["n_label_mismatches"] = int(mismatch.sum())
        result["labels_identical"] = not bool(mismatch.any())
        if getattr(ours, "y_walmsley", None) is not None:
            our_int = np.asarray(W.INTENSITY_CLASSES + ("<unlabelled>",), dtype=object)[
                np.asarray(ours.y_walmsley)[labelled].astype(np.int64)
            ]
            result["n_walmsley_label_mismatches"] = int((off["intensity"] != our_int).sum())
        if mismatch.any():
            idx = np.flatnonzero(mismatch)[:5]
            result["first_label_mismatches"] = [
                {"t_ns": int(off["t"][i]), "official": str(off["label"][i]), "ours": str(our_label[i])} for i in idx
            ]
        our_X = np.asarray(ours.X)[labelled]
        diffs = [
            float(np.max(np.abs(W.resample_windows(off["X"][i:i + 4096].astype(np.float64)) - our_X[i:i + 4096])))
            for i in range(0, len(our_X), 4096)
        ]
        result["max_abs_diff_X_30hz"] = max(diffs) if diffs else 0.0
    result["exact_agreement"] = bool(
        same_times and result["labels_identical"] and result["n_walmsley_label_mismatches"] in (0, None)
        and result["max_abs_diff_X_30hz"] is not None and result["max_abs_diff_X_30hz"] <= X_TOLERANCE
    )
    if check_features:
        result["features"] = compare_features(pid, data_dir, official, off)
        result["exact_agreement"] = result["exact_agreement"] and result["features"]["bit_identical"]
    result["seconds"] = round(time.time() - start, 1)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--pids", nargs="*", default=list(DEFAULT_PIDS))
    parser.add_argument("--data-dir", default="data/capture24")
    parser.add_argument("--processed-dir", default=str(pc.DEFAULT_PROCESSED_DIR))
    parser.add_argument("--third-party-dir", default=str(ob.DEFAULT_THIRD_PARTY_DIR))
    parser.add_argument("--out", default=None, help="optional JSON output path")
    parser.add_argument("--features", action="store_true",
                        help="also check that the official features of the official and of our windows are "
                             "bit-identical (slow: about a minute per person)")
    args = parser.parse_args(argv)

    pids = check_pids(args.pids, include_test=False)   # development people only
    official = ob.load_official(args.third_party_dir)
    print(f"Official code: {official.directory} (commit {official.commit})")

    results = []
    for pid in pids:
        res = compare_participant(pid, args.data_dir, args.processed_dir, official, check_features=args.features)
        results.append(res)
        print(
            f"{pid}: official {res['n_official_windows']} windows, ours {res['n_our_labelled_windows']} labelled "
            f"(+{res['n_our_unlabelled_windows_not_checkable']} unlabelled); start times identical: "
            f"{res['start_times_identical']} (only official {res['n_start_times_only_official']}, only ours "
            f"{res['n_start_times_only_ours']}); label mismatches: {res['n_label_mismatches']} "
            f"(Walmsley2020: {res['n_walmsley_label_mismatches']}); "
            f"max |dX| at 30 Hz: {res['max_abs_diff_X_30hz']}; "
            + (f"official features bit-identical: {res['features']['bit_identical']} "
               f"({res['features']['n_windows']} windows x {res['features']['n_features']}); " if args.features else "")
            + f"exact agreement: {res['exact_agreement']} "
            f"[{res['seconds']} s]",
            flush=True,
        )

    all_ok = all(r["exact_agreement"] for r in results)
    print("ALL EXACT" if all_ok else "MISMATCH")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "description": "Official prepare_data.make_windows (unchanged) vs our cache, development people only"
                           + ("; plus official features.extract_features on the official windows vs on our "
                              "windows as cut by the benchmark reproduction (bit identity)" if args.features else ""),
            "official_repo": "https://github.com/OxWearables/capture24",
            "official_commit": official.commit,
            "official_file_sha256": official.file_sha256,
            "our_git_commit": pc.git_commit(),
            "our_git_state": pc.git_state(),
            "our_params_hash": pc.params_hash(),
            "settings": {"winsec": W.WINDOW_SEC, "sample_rate": W.FS_RAW,
                         "schemes": [OFFICIAL_SCHEME, OFFICIAL_INTENSITY]},
            "x_tolerance": X_TOLERANCE,
            "all_exact": all_ok,
            "participants": results,
        }
        with open(out, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)
        print(f"Wrote {out}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
