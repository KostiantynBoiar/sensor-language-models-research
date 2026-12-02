"""Preprocesses CAPTURE-24 participants into the per-person window cache.

Usage (from the repository root):

    ./venv/bin/python src/preprocess.py                  # P001-P100, 4 workers
    ./venv/bin/python src/preprocess.py --pids P001 P002 --workers 1
    ./venv/bin/python src/preprocess.py --force          # ignore existing caches

The test people P101-P151 are refused unless --include-test is given
(pre-registration: they are only used for the logged benchmark reproduction
and the final test). A participant whose cache was written with the current
parameters (same params hash) is skipped.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

import processed_cache as pc
import windowing as W

DEV_PIDS = [f"P{i:03d}" for i in range(1, 101)]
MIN_FREE_GB = 5.0


TestParticipantError = W.TestParticipantError
"""Raised when a test participant is requested without --include-test."""


def check_pids(pids: list[str], include_test: bool) -> list[str]:
    """Validates IDs and refuses test people unless include_test."""
    for pid in pids:
        pc.pid_number(pid)
    test = [pid for pid in pids if pc.is_test_pid(pid)]
    if test and not include_test:
        raise TestParticipantError(
            f"Refusing to read test participants {test}; pass --include-test explicitly."
        )
    return sorted(set(pids))


def process_one(pid: str, data_dir: str, processed_dir: str, force: bool,
                include_test: bool = False) -> tuple[str, str, float, dict | None]:
    """Windows one participant and writes its cache. Returns (pid, status, seconds, meta).

    Test participants (P101-P151) are refused unless include_test=True."""
    check_pids([pid], include_test)
    start = time.time()
    if not force and pc.is_up_to_date(pid, processed_dir):
        return pid, "skipped", time.time() - start, pc.read_pid_meta(pid, processed_dir)
    data_dir = Path(data_dir)
    ann_dict = pd.read_csv(data_dir / "annotation-label-dictionary.csv")
    lookup = W.annotation_class_lookup(ann_dict)
    df = W.read_recording(data_dir / f"{pid}.csv.gz", include_test=include_test)
    n_samples = len(df)
    raw_ann = df["annotation"]
    unknown = sorted(set(raw_ann.dropna().astype(str).unique()) - set(lookup))
    ws = W.windows_from_dataframe(df, lookup, W.intensity_class_lookup(ann_dict))
    del df
    meta = pc.save_processed(
        pid, ws, processed_dir,
        extra_meta={"n_raw_samples": n_samples, "unmapped_annotations": unknown},
    )
    return pid, "processed", time.time() - start, meta


def free_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / 1e9


def main(argv: list[str] | None = None) -> int:
    # allow_abbrev=False: '--inc' must not silently mean '--include-test'
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--data-dir", default="data/capture24")
    parser.add_argument("--processed-dir", default=str(pc.DEFAULT_PROCESSED_DIR))
    parser.add_argument("--pids", nargs="*", default=None, help="default: P001-P100")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true", help="reprocess even if up to date")
    parser.add_argument("--include-test", action="store_true",
                        help="allow P101-P151 (only for the logged benchmark reproduction / final test)")
    args = parser.parse_args(argv)

    pids = check_pids(args.pids if args.pids else DEV_PIDS, args.include_test)
    processed_dir = Path(args.processed_dir)
    available = free_gb(processed_dir)
    print(f"Free disk space at {processed_dir}: {available:.1f} GB")
    if available < MIN_FREE_GB:
        print(f"Need at least {MIN_FREE_GB} GB free; aborting.")
        return 1

    start = time.time()
    results = []
    if args.workers <= 1:
        for pid in pids:
            results.append(process_one(pid, args.data_dir, str(processed_dir), args.force, args.include_test))
            print(f"{results[-1][0]}: {results[-1][1]} in {results[-1][2]:.1f}s", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [
                pool.submit(process_one, pid, args.data_dir, str(processed_dir), args.force, args.include_test)
                for pid in pids
            ]
            for future in as_completed(futures):
                results.append(future.result())
                pid, status, seconds, meta = results[-1]
                n = meta["n_windows"] if meta else "?"
                print(f"{pid}: {status} in {seconds:.1f}s ({n} windows)", flush=True)

    manifest = pc.write_manifest(processed_dir)
    totals = manifest["totals"]
    print(f"Done in {time.time() - start:.0f}s: {sum(r[1] == 'processed' for r in results)} processed, "
          f"{sum(r[1] == 'skipped' for r in results)} skipped")
    print(f"Manifest: {totals['n_participants']} participants, {totals['n_windows']} windows "
          f"({totals['n_labelled']} labelled, {totals['n_unlabelled']} unlabelled)")
    print(f"Class counts: {totals['class_counts']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
