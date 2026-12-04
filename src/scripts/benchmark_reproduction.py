"""One-time, logged reproduction of the CAPTURE-24 benchmark random forest.

Checks that OUR windows and labels (src/windowing.py) reproduce the benchmark's
per-window balanced random forest (WillettsSpecific2018, no HMM smoothing) on
the official split: train P001-P100, test P101-P151.

What is ours and what is official:

* windows and WillettsSpecific2018 labels: ours (windowing.windows_from_dataframe),
  only the labelled windows, as the benchmark. Features need the 100 Hz samples,
  so each window's 1000 raw samples [t, t + 10 s) are cut from the recording
  (as float32, as the benchmark's load_data reads them) before any resampling;
* features: the official features.extract_features(xyz, sample_rate=100),
  unchanged (github.com/OxWearables/capture24, third_party/capture24/);
* forest: imbalanced-learn BalancedRandomForestClassifier with the official
  rf.py DEFAULT_ATTRIBUTES (read from the file) plus what classifier.py passes
  (oob_score=True, random_state=42). bootstrap=True is set explicitly: the
  benchmark pins imbalanced-learn 0.12.4, whose default ('warn') meant True;
  from 0.13 the default is False (and oob_score=True would then fail).
  n_jobs is set to the local core count (it does not change the result).

Modes:

* ``--mode dry-run`` (default): development people only - train on the 80
  training people of data/splits/capture24_split.json, test on its 20
  validation people. Writes results/benchmark_reproduction/dry_run_metrics.json.
* ``--mode final --include-test``: train P001-P100, test P101-P151. Runs once.
  The re-run guard is tied to fixed paths of the repository, not to --out-dir:
  it refuses if TEST_ACCESS_LOG.md already logs the benchmark forest
  reproduction, if <repo>/results/benchmark_reproduction/metrics.json or
  final_run.lock exists (the lock is written before any test person is read),
  if --out-dir is anything other than that folder, or if no dry run was done.
  There is no override flag: redoing it would need a deliberate edit of the
  access log. On the test people it computes ONLY the
  forest's predictions and aggregate metrics (macro-F1, Cohen's kappa,
  Matthews phi, accuracy, per-class F1 and support) plus window and label
  counts; nothing about the test people is written to disk except these
  aggregates (their windows and features stay in memory).

Development people's features are cached in data/benchmark_reproduction/
(gitignored) so the final run reuses the ones from the dry run; test people
are never cached.

Usage (repository root):

    ./venv/bin/python src/scripts/benchmark_reproduction.py --mode dry-run
    ./venv/bin/python src/scripts/benchmark_reproduction.py --mode final --include-test
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from importlib import metadata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import official_benchmark as ob
import processed_cache as pc
import windowing as W
from data_processing import load_split
from processed_cache import DEV_PIDS, check_pids

TEST_PIDS = [f"P{i:03d}" for i in range(101, 152)]
SEED = 42
REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path("results/benchmark_reproduction")
FIXED_OUT_DIR = REPO_ROOT / OUT_DIR
"""Where the final run writes; the re-run guard checks this folder, whatever --out-dir says."""
TEST_ACCESS_LOG = REPO_ROOT / "TEST_ACCESS_LOG.md"
FINAL_RUN_LOG_MARKER = "benchmark forest reproduction"
"""A '## ' heading of TEST_ACCESS_LOG.md containing this text means the one-time run is spent."""
FINAL_NAME = "metrics.json"
FINAL_LOCK_NAME = "final_run.lock"
"""Created in FIXED_OUT_DIR before any test person is read; its existence refuses
--mode final, so a crashed or interrupted final run cannot be silently redone."""
DRY_NAME = "dry_run_metrics.json"
DRY_ANNOMODE_NAME = "dry_run_annomode_metrics.json"
DEV_FEATURE_CACHE = Path("data/benchmark_reproduction/dev_features")
PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "imbalanced-learn", "statsmodels", "joblib")

# Published reference (Chan et al. 2024, Sci Data 11:1135, Table 5b and Methods;
# identical in arXiv:2402.19229v1): RF without HMM, WillettsSpecific2018 labels.
PUBLISHED = {
    "source": "Chan et al. (2024) Sci Data 11:1135, doi:10.1038/s41597-024-03960-3, Table 5(b), row RF",
    "macro_f1": 0.388, "macro_f1_ci": [0.386, 0.390],
    "cohen_kappa": 0.514, "cohen_kappa_ci": [0.512, 0.516],
    "mcc_phi": 0.519, "mcc_phi_ci": [0.518, 0.521],
    "n_windows_total": 922199, "n_windows_derivation_P001_P100": 618129, "n_windows_test_P101_P151": 304070,
}
# Benchmark.ipynb output at the official commit (current prepare_data.py), RF
# without smoothing on Walmsley2020 labels: test-set supports per class.
NOTEBOOK_WALMSLEY_TEST_SUPPORT = {
    "source": "Benchmark.ipynb output (github.com/OxWearables/capture24 @ f861b44), 'Random Forest, no smoothing'",
    "light": 64484, "moderate-vigorous": 18376, "sedentary": 115213, "sleep": 110375, "total": 308448,
    "macro_f1": 0.706, "cohen_kappa": 0.647, "accuracy": 0.76,
}

_OFFICIAL: ob.OfficialCode | None = None


def final_run_refusals(out_dir: Path) -> list[str]:
    """Reasons why --mode final must not run (empty list: allowed).

    Tied to fixed repository paths (the access log and FIXED_OUT_DIR), so a
    different --out-dir cannot bypass it.
    """
    reasons = []
    try:
        log = TEST_ACCESS_LOG.read_text(encoding="utf-8")
    except OSError:
        log = None
        reasons.append(f"{TEST_ACCESS_LOG} is missing; the test-people access log must exist before any access")
    if log is not None and any(
        line.startswith("## ") and FINAL_RUN_LOG_MARKER in line.lower() for line in log.splitlines()
    ):
        reasons.append(f"{TEST_ACCESS_LOG.name} logs the {FINAL_RUN_LOG_MARKER} on P101-P151: "
                       "its one-time use is spent")
    if (FIXED_OUT_DIR / FINAL_NAME).exists():
        reasons.append(f"{FIXED_OUT_DIR / FINAL_NAME} exists: the final run has already been done")
    if (FIXED_OUT_DIR / FINAL_LOCK_NAME).exists():
        reasons.append(f"{FIXED_OUT_DIR / FINAL_LOCK_NAME} exists: a final run has already been started")
    if Path(out_dir).resolve() != FIXED_OUT_DIR.resolve():
        reasons.append(f"--out-dir must be {FIXED_OUT_DIR} for --mode final (got {out_dir})")
    if not (FIXED_OUT_DIR / DRY_NAME).exists():
        reasons.append(f"no dry run found ({FIXED_OUT_DIR / DRY_NAME}); run --mode dry-run first")
    return reasons


def write_final_lock() -> Path:
    """Records that the final run has started, before any test person is read.

    Raises:
        FileExistsError: If the lock already exists (exclusive create).
    """
    FIXED_OUT_DIR.mkdir(parents=True, exist_ok=True)
    lock = FIXED_OUT_DIR / FINAL_LOCK_NAME
    with open(lock, "x", encoding="utf-8") as file:
        json.dump({"started_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                   "our_git_state": pc.git_state(),
                   "note": "final run on P101-P151 started; this file refuses any further --mode final"},
                  file, indent=2)
    return lock


def _init_worker(third_party_dir: str) -> None:
    global _OFFICIAL
    _OFFICIAL = ob.load_official(third_party_dir)


def benchmark_inputs(pid: str, data_dir: str, include_test: bool = False) -> dict:
    """Our labelled windows of one participant -> official features (in memory).

    include_test must be True to read a test participant (P101-P151).

    Returns:
        {"pid", "t" (n,) int64, "y" (n,) int8 class index, "features" (n, k) float64,
         "feature_names", "n_windows_all" (incl. unlabelled), "walmsley" (n,) int, "walmsley_names"}.
    """
    data_dir = Path(data_dir)
    ann_dict = pd.read_csv(data_dir / "annotation-label-dictionary.csv")
    lookup = W.annotation_class_lookup(ann_dict)
    check_pids([pid], include_test)
    df = W.read_recording(data_dir / f"{pid}.csv.gz", include_test=include_test)
    ws = W.windows_from_dataframe(df, lookup, W.intensity_class_lookup(ann_dict))
    labelled = ws.y >= 0
    t, y, walmsley = ws.t[labelled], ws.y[labelled], ws.y_walmsley[labelled]
    y_annomode = ws.y_annomode[labelled]

    time_ns = W.parse_time_ns(df["time"])
    if not np.all(np.diff(time_ns) >= 0):
        raise ValueError(f"{pid}: timestamps not sorted")
    starts = np.searchsorted(time_ns, t, side="left")
    ends = np.searchsorted(time_ns, t + W.WINDOW_NS, side="left")
    if not np.all(ends - starts == W.SAMPLES_RAW):
        raise ValueError(f"{pid}: a labelled window does not hold exactly {W.SAMPLES_RAW} samples")
    idx = starts[:, None] + np.arange(W.SAMPLES_RAW)[None, :]
    xyz = df[["x", "y", "z"]].to_numpy(np.float32)       # benchmark load_data: dtype 'f4'
    X = xyz[idx]                                          # (n, 1000, 3) float32 at 100 Hz
    n_all = len(ws)
    del df, xyz, ws

    rows = [_OFFICIAL.features.extract_features(x, sample_rate=W.FS_RAW) for x in X]
    feats = pd.DataFrame(rows)
    return {
        "pid": pid, "t": t, "y": y, "y_annomode": y_annomode, "features": feats.to_numpy(np.float64),
        "feature_names": list(feats.columns), "n_windows_all": int(n_all),
        "walmsley": walmsley, "walmsley_names": list(W.INTENSITY_CLASSES),
    }


def _cache_path(cache_dir: Path, pid: str) -> Path:
    return cache_dir / f"{pid}.npz"


def load_dev_cached(pid: str, cache_dir: Path, official_commit: str | None) -> dict | None:
    path = _cache_path(cache_dir, pid)
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        if meta.get("params_hash") != pc.params_hash() or meta.get("official_commit") != official_commit:
            return None
        if "y_annomode" not in z.files:
            return None
        out = {k: z[k] for k in ("t", "y", "y_annomode", "features", "walmsley")}
    return {**out, **{k: meta[k] for k in ("pid", "feature_names", "n_windows_all", "walmsley_names")}}


def save_dev_cached(res: dict, cache_dir: Path, official_commit: str | None) -> None:
    if pc.is_test_pid(res["pid"]):
        raise ValueError("test people are never cached")
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta = {k: res[k] for k in ("pid", "feature_names", "n_windows_all", "walmsley_names")}
    meta.update(params_hash=pc.params_hash(), official_commit=official_commit)
    tmp = cache_dir / f"{res['pid']}.tmp.npz"
    np.savez(tmp, t=res["t"], y=res["y"], y_annomode=res["y_annomode"], features=res["features"],
             walmsley=res["walmsley"], meta=json.dumps(meta))
    tmp.replace(_cache_path(cache_dir, res["pid"]))


def progress_line(res: dict, done: int, total: int, seconds: float) -> str:
    """Progress output; never names a test participant or its window counts."""
    if pc.is_test_pid(res["pid"]):
        return f"  test participant [{done}/{total}, {seconds:.0f}s]"
    return f"  {res['pid']}: {len(res['y'])} labelled windows [{done}/{total}, {seconds:.0f}s]"


def gather(pids: list[str], data_dir: str, third_party_dir: str, workers: int, cache_dir: Path,
           official_commit: str | None, include_test: bool = False) -> list[dict]:
    """benchmark_inputs for all pids (dev people from/to the cache, test people in memory only)."""
    results, todo = {}, []
    for pid in pids:
        cached = None if pc.is_test_pid(pid) else load_dev_cached(pid, cache_dir, official_commit)
        if cached is not None:
            results[pid] = cached
        else:
            todo.append(pid)
    print(f"{len(pids) - len(todo)} participants from the dev feature cache, {len(todo)} to compute", flush=True)
    if todo:
        start = time.time()
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(third_party_dir,)) as pool:
            jobs = pool.map(benchmark_inputs, todo, [data_dir] * len(todo), [include_test] * len(todo))
            for done, res in enumerate(jobs, 1):
                results[res["pid"]] = res
                if not pc.is_test_pid(res["pid"]):
                    save_dev_cached(res, cache_dir, official_commit)
                print(progress_line(res, done, len(todo), time.time() - start), flush=True)
    names = {tuple(r["feature_names"]) for r in results.values()}
    if len(names) != 1:
        raise ValueError(f"feature names differ between participants: {names}")
    return [results[pid] for pid in pids]


def apply_label_rule(parts: list[dict], rule: str) -> list[dict]:
    """'benchmark': windows/labels of the current official prepare_data.py (y).
    'annomode' (development investigation only): the pre-July-2023 official rule
    - label = mapped mode of the raw annotation with 'unannotated' counted as a
    value; windows whose mode is 'unannotated' are dropped (our y_annomode)."""
    if rule == "benchmark":
        return parts
    if rule != "annomode":
        raise ValueError(rule)
    out = []
    for p in parts:
        keep = np.asarray(p["y_annomode"]) >= 0
        q = {k: (v[keep] if isinstance(v, np.ndarray) and v.shape[:1] == keep.shape else v) for k, v in p.items()}
        q["y"] = np.asarray(p["y_annomode"])[keep]
        out.append(q)
    return out


def stack(parts: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = np.concatenate([p["features"] for p in parts])
    y = np.asarray(W.ACTIVITY_CLASSES, dtype=object)[np.concatenate([p["y"] for p in parts]).astype(np.int64)]
    groups = np.concatenate([[p["pid"]] * len(p["y"]) for p in parts])
    return X, y.astype(str), groups


def count_summary(parts: list[dict]) -> dict:
    """Window and label counts (WillettsSpecific2018 and, for comparison, Walmsley2020)."""
    y = np.concatenate([p["y"] for p in parts]).astype(np.int64)
    w_names = parts[0]["walmsley_names"]
    w = np.concatenate([p["walmsley"] for p in parts]).astype(np.int64)
    return {
        "n_participants": len(parts),
        "n_windows_all_including_unlabelled": int(sum(p["n_windows_all"] for p in parts)),
        "n_labelled_windows": int(y.size),
        "willetts_specific_2018_counts": {
            name: int(c) for name, c in zip(W.ACTIVITY_CLASSES, np.bincount(y, minlength=len(W.ACTIVITY_CLASSES)))
        },
        "walmsley_2020_counts": {
            name: int(c) for name, c in zip(w_names, np.bincount(w[w >= 0], minlength=len(w_names)))
        },
        "walmsley_2020_unlabelled": int((w < 0).sum()),
    }


def forest_params(official: ob.OfficialCode, n_jobs: int, seed: int = SEED) -> dict:
    params = dict(official.rf_default_attributes)
    params.update(oob_score=True, random_state=seed)      # classifier.py: Classifier('rf', seed=42)
    params["bootstrap"] = True                            # imbalanced-learn 0.12.4 default ('warn' -> True)
    params["n_jobs"] = n_jobs
    return params


def score(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    from sklearn import metrics

    labels = sorted(set(W.ACTIVITY_CLASSES))
    f1 = metrics.f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    support = [int((y_true == name).sum()) for name in labels]
    return {
        "macro_f1": float(metrics.f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "cohen_kappa": float(metrics.cohen_kappa_score(y_true, y_pred)),
        "mcc_phi": float(metrics.matthews_corrcoef(y_true, y_pred)),
        "accuracy": float(metrics.accuracy_score(y_true, y_pred)),
        "per_class": {name: {"f1": float(f), "support": s} for name, f, s in zip(labels, f1, support)},
    }


def versions() -> dict:
    out = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def run(train_pids: list[str], test_pids: list[str], args, official: ob.OfficialCode) -> dict:
    from imblearn.ensemble import BalancedRandomForestClassifier

    started = dt.datetime.now(dt.timezone.utc)
    cache_dir = Path(args.dev_feature_cache)
    train = gather(train_pids, args.data_dir, args.third_party_dir, args.workers, cache_dir, official.commit)
    train = apply_label_rule(train, args.label_rule)
    X_train, y_train, _ = stack(train)
    params = forest_params(official, args.n_jobs, args.seed)
    print(f"Fitting BalancedRandomForestClassifier on {len(y_train)} windows: {params}", flush=True)
    t0 = time.time()
    model = BalancedRandomForestClassifier(**params)
    model.fit(X_train, y_train)
    fit_seconds = time.time() - t0
    train_counts = count_summary(train)
    feature_names = train[0]["feature_names"]
    del train, X_train, y_train

    test = gather(test_pids, args.data_dir, args.third_party_dir, args.workers, cache_dir, official.commit,
                  include_test=args.include_test)
    if test[0]["feature_names"] != feature_names:
        raise ValueError("test feature names differ from training")
    test = apply_label_rule(test, args.label_rule)
    X_test, y_test, _ = stack(test)
    y_pred = model.predict(X_test)
    result = {
        "metrics": score(y_test, y_pred),
        "train_counts": train_counts,
        "test_counts": count_summary(test),
    }
    del test, X_test, y_test, y_pred
    result.update(
        started_utc=started.isoformat(timespec="seconds"),
        finished_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        fit_seconds=round(fit_seconds, 1),
        oob_score_train=float(model.oob_score_),
        n_features=len(feature_names),
        feature_names=feature_names,
        forest_params=params,
    )
    return result


def comparison(metrics_: dict, test_counts: dict) -> dict:
    walmsley = test_counts["walmsley_2020_counts"]
    return {
        "macro_f1_minus_published": round(metrics_["macro_f1"] - PUBLISHED["macro_f1"], 4),
        "cohen_kappa_minus_published": round(metrics_["cohen_kappa"] - PUBLISHED["cohen_kappa"], 4),
        "mcc_phi_minus_published": round(metrics_["mcc_phi"] - PUBLISHED["mcc_phi"], 4),
        "test_windows_minus_published": test_counts["n_labelled_windows"] - PUBLISHED["n_windows_test_P101_P151"],
        "test_windows_minus_notebook": test_counts["n_labelled_windows"] - NOTEBOOK_WALMSLEY_TEST_SUPPORT["total"],
        "walmsley_counts_minus_notebook": {
            name: walmsley.get(name, 0) - NOTEBOOK_WALMSLEY_TEST_SUPPORT[name]
            for name in ("light", "moderate-vigorous", "sedentary", "sleep")
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--mode", choices=("dry-run", "final"), default="dry-run")
    parser.add_argument("--include-test", action="store_true",
                        help="required for --mode final: allows P101-P151 (logged, one-time use)")
    parser.add_argument("--data-dir", default="data/capture24")
    parser.add_argument("--split-file", default="data/splits/capture24_split.json")
    parser.add_argument("--third-party-dir", default=str(ob.DEFAULT_THIRD_PARTY_DIR))
    parser.add_argument("--out-dir", default=str(FIXED_OUT_DIR),
                        help="dry runs only; --mode final always uses the fixed results folder")
    parser.add_argument("--dev-feature-cache", default=str(DEV_FEATURE_CACHE))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--n-jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--seed", type=int, default=SEED, help="forest seed (dry runs only; final uses 42)")
    parser.add_argument("--label-rule", choices=("benchmark", "annomode"), default="benchmark",
                        help="annomode: dry-run investigation of the pre-2023 official window rule")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    if args.mode == "final" and (args.label_rule != "benchmark" or args.seed != SEED):
        print("--label-rule annomode and --seed are development-people investigations; not allowed with --mode final.")
        return 2
    if args.mode == "final":
        refusals = final_run_refusals(out_dir)
        if refusals:
            print("Refusing --mode final (the test people P101-P151 are not touched):")
            for reason in refusals:
                print(f"  - {reason}")
            return 2
        train_pids = check_pids(DEV_PIDS, include_test=False)
        test_pids = check_pids(TEST_PIDS, include_test=args.include_test)
        write_final_lock()
        out_name = FINAL_NAME
    else:
        split = load_split(args.split_file)
        train_pids = check_pids(split["train"], include_test=False)
        test_pids = check_pids(split["validation"], include_test=False)
        out_name = DRY_NAME if args.label_rule == "benchmark" else DRY_ANNOMODE_NAME
        if args.seed != SEED:
            out_name = out_name.replace(".json", f"_seed{args.seed}.json")

    official = ob.load_official(args.third_party_dir)
    print(f"Mode {args.mode}: {len(train_pids)} train, {len(test_pids)} test participants; "
          f"official code commit {official.commit}", flush=True)
    result = run(train_pids, test_pids, args, official)

    payload = {
        "mode": args.mode,
        "description": (
            "Benchmark random forest (official features.py + BalancedRandomForestClassifier settings) "
            "on OUR windows/labels, WillettsSpecific2018, per-window, no HMM."
        ),
        "train_pids": f"{train_pids[0]}..{train_pids[-1]} ({len(train_pids)})" if args.mode == "final" else train_pids,
        "test_pids": f"{test_pids[0]}..{test_pids[-1]} ({len(test_pids)})" if args.mode == "final" else test_pids,
        "our_git_commit": pc.git_commit(),
        "our_git_state": pc.git_state(),
        "our_params_hash": pc.params_hash(),
        "official_repo": "https://github.com/OxWearables/capture24",
        "official_commit": official.commit,
        "official_file_sha256": official.file_sha256,
        "package_versions": versions(),
        "seed": args.seed,
        "label_rule": args.label_rule,
        **result,
    }
    if args.mode == "final":
        payload["published"] = PUBLISHED
        payload["notebook_walmsley_test_support"] = NOTEBOOK_WALMSLEY_TEST_SUPPORT
        payload["comparison"] = comparison(result["metrics"], result["test_counts"])
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / out_name, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)
    m = result["metrics"]
    print(f"macro-F1 {m['macro_f1']:.4f}  kappa {m['cohen_kappa']:.4f}  phi {m['mcc_phi']:.4f}  "
          f"accuracy {m['accuracy']:.4f}  ({result['test_counts']['n_labelled_windows']} test windows)")
    print(f"Wrote {out_dir / out_name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
