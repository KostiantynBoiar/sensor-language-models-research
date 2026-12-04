"""The rule baseline (proposal, 'The rule baseline' and Table tab:readouts).

"A simple classifier that predicts the activity from what the rules compute,
with no network on the raw signal and no text." Two inputs per window:

* ``features``   the 37 caption features. Roll (20-23, 29) and the dominant
  frequency and its power share (32, 33) are NaN where undefined; they are
  imputed with the TRAINING median of their defined values, and one
  missing-indicator column per undefined group (roll, no rhythm) is appended
  (groups are all-or-none, so one column per group carries all the
  information): 37 + 2 = 39 columns. Median and indicators are fitted on
  training people only.
* ``indicators`` the 175 statement indicators
  (DataProcessing.features_to_indicators_batch, percentiles fitted on the
  training people, provenance checked).

Four readouts (src/readouts.py) x two inputs = eight candidates. Each gets
exactly the four pre-declared trials of TRIAL_GRIDS, fitted with seed
TUNING_SEED on the labelled windows (WillettsSpecific2018, 10 classes;
unlabelled -1 dropped) of the 80 training people and scored on the 20
validation people. A candidate's score is its best trial's validation
macro-F1; the best candidate is THE rule baseline. Then every candidate's best
trial is refitted with seeds SEEDS and the mean and per-seed validation scores
are reported; the selection itself uses only the tuning-seed validation
macro-F1 (pre-declared), ties broken by CANDIDATE order.

Diagnostics (proposal: 'movement- and time-only models'; reference rows, not
candidates): the selected readout with its selected setting and seed
TUNING_SEED on
* movement-only: the caption features computed from acceleration magnitude
  alone (MOVEMENT_FEATURES, + the no-rhythm indicator);
* time-only: the time of day of the window centre (local clock time of the
  recording) as sin and cos of 2 pi hour / 24.

Test people P101-P151 are never read: every loader refuses them.

Run from the repository root (writes results/rule_baseline/ and
data/rule_baseline/; fitted trials are cached in data/rule_baseline/fits/ so
an interrupted run resumes):

    ./venv/bin/python src/scripts/rule_baseline.py
"""

from __future__ import annotations

import argparse
import datetime as dt
import functools
import hashlib
import json
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/

import numpy as np

import feature_cache as fc
import processed_cache as pc
import windowing as W
from caption_features import UNDEFINED_FEATURE_GROUPS, undefined_mask
from data_processing import (
    ALL_STATEMENTS, SPLIT_FILENAME, UNDEFINED_GROUP_NAMES, DataProcessing, caption_rules_hash, file_sha256,
)
from readouts import BRF_BENCHMARK_PARAMS, CLASS_WEIGHT, MLP_BATCH, MLP_EPOCHS, MLP_LR, RFF_DIM, make_readout

# --- pre-declared design (fixed before the run on real data) --------------- #
INPUTS: tuple[str, ...] = ("features", "indicators")
READOUTS: tuple[str, ...] = ("logreg", "rff", "brf", "mlp")
CANDIDATES: tuple[tuple[str, str], ...] = tuple((r, i) for r in READOUTS for i in INPUTS)

TRIAL_GRIDS: dict[str, tuple[dict, ...]] = {
    # inverse L2 strength; sklearn's loss is C * sum(log-loss) + |w|^2 / 2 over ~500k windows
    "logreg": ({"C": 1e-4}, {"C": 1e-3}, {"C": 1e-2}, {"C": 1.0}),
    # Gaussian-kernel length-scale in units of sqrt(d) x C
    "rff": (
        {"bandwidth": 0.5, "C": 1e-3}, {"bandwidth": 0.5, "C": 1.0},
        {"bandwidth": 2.0, "C": 1e-3}, {"bandwidth": 2.0, "C": 1.0},
    ),
    # first trial = the benchmark forest exactly; always n_estimators=3000
    "brf": (
        {"min_samples_leaf": 1, "max_features": "sqrt"}, {"min_samples_leaf": 10, "max_features": "sqrt"},
        {"min_samples_leaf": 1, "max_features": 0.3}, {"min_samples_leaf": 10, "max_features": 0.3},
    ),
    # hidden units x AdamW (decoupled) weight decay
    "mlp": (
        {"hidden": 128, "weight_decay": 1e-3}, {"hidden": 128, "weight_decay": 1e-1},
        {"hidden": 512, "weight_decay": 1e-3}, {"hidden": 512, "weight_decay": 1e-1},
    ),
}
assert all(len(g) == 4 for g in TRIAL_GRIDS.values())

TUNING_SEED = 0
SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
SELECTION_METRIC = "macro_f1"

MOVEMENT_FEATURES: tuple[int, ...] = (12, 13, 14, 15, 27, 30, 31, 32, 33, 34, 36)
"""Caption features computed from acceleration magnitude (|a| - 1 g) only:
its mean, std, min, max and trend; peak and drop counts; dominant frequency
and its power share; still-period and rhythmic-movement events. Nothing from
the axes, pitch or roll."""

N_CLASSES = len(W.ACTIVITY_CLASSES)
PERCENTILES_PATH = Path("data/splits/feature_percentiles.npy")
OUTPUT_DIR = Path("results/rule_baseline")
DATA_OUTPUT_DIR = Path("data/rule_baseline")


class TestPeopleError(ValueError):
    """Raised when the rule baseline is asked to read a test person (P101-P151)."""


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #

def check_development_pids(pids, split: dict | None = None) -> None:
    """Raises TestPeopleError if any PID is a test person (P101-P151 or in split['test'])."""
    test = set(split["test"]) if split else set()
    bad = sorted(p for p in pids if pc.is_test_pid(p) or p in test)
    if bad:
        raise TestPeopleError(f"Refusing to read test people {bad}; the rule baseline uses P001-P100 only")


def load_people(pids: list[str], processed_dir: Path = pc.DEFAULT_PROCESSED_DIR,
                split: dict | None = None) -> dict:
    """Labelled windows of the given development people.

    Returns:
        {"features": (n, 37) float32, "y": (n,) int64 in 0..9, "t": (n,) int64 ns,
         "person": (n,) int64 index into pids, "pids": list}. Unlabelled windows are dropped.
    """
    check_development_pids(pids, split)
    parts = {"features": [], "y": [], "t": [], "person": []}
    for k, pid in enumerate(pids):
        feats = np.asarray(fc.load_or_compute_features(pid, processed_dir, write=False))
        ws = pc.load_processed(pid, processed_dir)
        if len(ws) != len(feats):
            raise ValueError(f"{pid}: {len(feats)} feature rows but {len(ws)} windows")
        y = np.asarray(ws.y, dtype=np.int64)
        keep = y >= 0
        parts["features"].append(np.asarray(feats[keep], dtype=np.float32))
        parts["y"].append(y[keep])
        parts["t"].append(np.asarray(ws.t, dtype=np.int64)[keep])
        parts["person"].append(np.full(int(keep.sum()), k, dtype=np.int64))
    data = {key: np.concatenate(v) for key, v in parts.items()}
    data["pids"] = list(pids)
    return data


def load_train_validation(dp: DataProcessing, processed_dir: Path = pc.DEFAULT_PROCESSED_DIR) -> tuple[dict, dict]:
    split = dp.load_split()
    train, val = split["train"], split["validation"]
    if set(train) & set(val):
        raise ValueError(f"Training and validation people overlap: {sorted(set(train) & set(val))}")
    check_development_pids(train + val, split)
    return load_people(train, processed_dir, split), load_people(val, processed_dir, split)


class FeatureImputer:
    """Training-median imputation of the undefined caption features plus one
    missing-indicator column per undefined group (fitted on training rows only)."""

    def fit(self, features: np.ndarray) -> "FeatureImputer":
        features = np.asarray(features, dtype=np.float64)
        undefined_mask(features)                         # NaN only in whole groups
        self.median_ = np.zeros(features.shape[1])
        for col in range(features.shape[1]):
            values = features[:, col]
            defined = values[~np.isnan(values)]
            self.median_[col] = np.median(defined) if defined.size else 0.0
        self.n_features_ = features.shape[1]
        return self

    def transform(self, features: np.ndarray) -> np.ndarray:
        features = np.asarray(features, dtype=np.float64)
        if features.shape[1] != self.n_features_:
            raise ValueError(f"Expected {self.n_features_} columns, got {features.shape[1]}")
        masks = undefined_mask(features)
        out = np.where(np.isnan(features), self.median_[None, :], features)
        indicators = np.stack([masks[name] for name in UNDEFINED_GROUP_NAMES], axis=1)
        return np.concatenate([out, indicators], axis=1).astype(np.float32)

    def column_names(self) -> list[str]:
        return [f"feature_{i}" for i in range(self.n_features_)] + [f"undefined_{g}" for g in UNDEFINED_GROUP_NAMES]


def hour_features(t_ns: np.ndarray) -> np.ndarray:
    """(n, 2) sin and cos of 2 pi hour / 24 at the window centre (t + 5 s)."""
    seconds = (np.asarray(t_ns, dtype=np.int64) // 1_000_000_000 + W.WINDOW_SEC / 2) % 86400
    angle = 2 * np.pi * seconds / 86400
    return np.stack([np.sin(angle), np.cos(angle)], axis=1).astype(np.float32)


def build_inputs(train: dict, val: dict, dp: DataProcessing) -> tuple[dict, dict]:
    """{input name: (X_train, X_val)} for the two rule inputs and the two
    diagnostics, and a description of each. Imputation is fitted on train only."""
    imputer = FeatureImputer().fit(train["features"])
    feats_tr, feats_va = imputer.transform(train["features"]), imputer.transform(val["features"])
    rhythm_col = 37 + UNDEFINED_GROUP_NAMES.index("no_rhythm")
    movement_cols = list(MOVEMENT_FEATURES) + [rhythm_col]
    inputs = {
        "features": (feats_tr, feats_va),
        "indicators": (dp.features_to_indicators_batch(train["features"]).astype(np.float32),
                       dp.features_to_indicators_batch(val["features"]).astype(np.float32)),
        "movement_only": (feats_tr[:, movement_cols], feats_va[:, movement_cols]),
        "time_only": (hour_features(train["t"]), hour_features(val["t"])),
    }
    info = {
        "features": {"columns": imputer.column_names(),
                     "imputation_median_from_training": dict(zip(
                         [str(c) for c in sorted({c for g in UNDEFINED_FEATURE_GROUPS.values() for c in g})],
                         [float(imputer.median_[c]) for c in sorted({c for g in UNDEFINED_FEATURE_GROUPS.values() for c in g})]))},
        "indicators": {"n_columns": len(ALL_STATEMENTS)},
        "movement_only": {"columns": [imputer.column_names()[c] for c in movement_cols]},
        "time_only": {"columns": ["sin(2 pi hour/24)", "cos(2 pi hour/24)"], "hour_at": "window start + 5 s, local clock"},
    }
    return inputs, info


# --------------------------------------------------------------------------- #
# Scoring and selection
# --------------------------------------------------------------------------- #

def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray, labels: list[int]) -> float:
    """Mean recall over the classes of labels that occur in y_true (sklearn's
    balanced_accuracy_score, which has no labels argument, on a confusion
    matrix pinned to labels)."""
    from sklearn import metrics

    cm = metrics.confusion_matrix(y_true, y_pred, labels=labels)
    support = cm.sum(axis=1)
    present = support > 0
    return float(np.mean(np.diag(cm)[present] / support[present]))


def score(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Validation metrics on the fixed 10-class list (labels pinned to 0..9)."""
    from sklearn import metrics

    labels = list(range(N_CLASSES))
    f1 = metrics.f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "macro_f1": float(f1.mean()),
        "balanced_accuracy": balanced_accuracy(y_true, y_pred, labels),
        "cohen_kappa": float(metrics.cohen_kappa_score(y_true, y_pred, labels=labels)),
        "accuracy": float(metrics.accuracy_score(y_true, y_pred)),
        "per_class_f1": {W.ACTIVITY_CLASSES[k]: float(f1[k]) for k in labels},
    }


def best_trial(trials: list[dict]) -> int:
    """Index of the trial with the highest validation macro-F1 (first on ties)."""
    scores = [t["validation"][SELECTION_METRIC] for t in trials]
    return int(np.argmax(scores))


def select_candidate(candidates: dict[str, dict]) -> str:
    """Key of the candidate whose best trial has the highest VALIDATION
    macro-F1 (first in insertion order on ties). Only
    candidates[key]['best']['validation'] is read."""
    keys = list(candidates)
    scores = [candidates[k]["best"]["validation"][SELECTION_METRIC] for k in keys]
    return keys[int(np.argmax(scores))]


def candidate_key(readout: str, input_name: str) -> str:
    return f"{readout}/{input_name}"


# --------------------------------------------------------------------------- #
# Fitting with a resumable cache
# --------------------------------------------------------------------------- #

def array_digest(*arrays: np.ndarray) -> str:
    """SHA-256 over the dtype, shape and bytes of the given arrays, in order."""
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(f"{a.dtype.str}{a.shape}".encode())
        h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def fit_code_digest() -> str:
    """SHA-256 of the code that turns a fitted readout into a cached result:
    readouts.py, and the source of fit_and_score, score and balanced_accuracy."""
    import inspect

    parts = [pc.source_sha256(Path(__file__).resolve().parents[1] / "readouts.py")]
    parts += [inspect.getsource(f) for f in (fit_and_score, score, balanced_accuracy)]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def _fit_id(readout: str, input_name: str, params: dict, seed: int, data_hash: str, input_hash: str) -> str:
    """Cache key: readout, input, params, seed, the data hash (split, percentiles,
    feature/window/caption hashes), the digest of the actual input arrays,
    the fitting and scoring code and the package versions."""
    blob = json.dumps({"r": readout, "i": input_name, "p": params, "s": seed, "d": data_hash,
                       "x": input_hash, "code": fit_code_digest(), "versions": _versions()},
                      sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:20]


def input_hashes(inputs: dict, y_tr: np.ndarray, y_va: np.ndarray) -> dict[str, str]:
    """{input name: array_digest(X_train, X_val, y_train, y_val)}."""
    return {name: array_digest(X_tr, X_va, y_tr, y_va) for name, (X_tr, X_va) in inputs.items()}


def fit_and_score(readout: str, input_name: str, params: dict, seed: int, inputs: dict,
                  y_tr: np.ndarray, y_va: np.ndarray, n_jobs: int, cache_dir: Path | None,
                  data_hash: str, keep_proba: bool = False, input_hash: str | None = None) -> dict:
    """Fits one readout on the training windows and scores it on validation.
    Cached by _fit_id (input_hash: array_digest of this input's arrays and the
    labels; computed here if not given)."""
    if input_hash is None:
        input_hash = array_digest(*inputs[input_name], y_tr, y_va)
    fit_id = _fit_id(readout, input_name, params, seed, data_hash, input_hash)
    path = cache_dir / f"{fit_id}.npz" if cache_dir else None
    if path is not None and path.exists():
        cached = np.load(path, allow_pickle=False)
        result = json.loads(str(cached["result"]))
        result["from_cache"] = True
        if keep_proba:
            result["proba"] = cached["proba"]
        return result
    X_tr, X_va = inputs[input_name]
    t0 = time.time()
    model = make_readout(readout, params, seed=seed, n_jobs=n_jobs).fit(X_tr, y_tr)
    fit_seconds = time.time() - t0
    t0 = time.time()
    full = model.predict_proba_full(X_va, N_CLASSES)
    predict_seconds = time.time() - t0
    result = {
        "readout": readout, "input": input_name, "params": params, "seed": seed,
        "validation": score(y_va, np.argmax(full, axis=1)),
        "fit_seconds": round(fit_seconds, 1), "predict_seconds": round(predict_seconds, 1),
    }
    if hasattr(model, "converged_"):
        result["converged"] = bool(model.converged_)
        result["n_iter"] = model.n_iter_
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, result=json.dumps(result), proba=full)
        tmp.replace(path)
    result["from_cache"] = False
    if keep_proba:
        result["proba"] = full
    return result


def _short(r: dict) -> str:
    v = r["validation"]
    extra = "" if r.get("converged", True) else " (not converged)"
    return (f"{r['readout']}/{r['input']} {r['params']} seed {r['seed']}: macro-F1 {v['macro_f1']:.4f} "
            f"[{r['fit_seconds']}s fit, {r['predict_seconds']}s predict{', cached' if r['from_cache'] else ''}]{extra}")


def run(inputs: dict, y_tr: np.ndarray, y_va: np.ndarray, n_jobs: int = -1, cache_dir: Path | None = None,
        data_hash: str = "", all_seeds: bool = True, diagnostics: bool = True, grids: dict | None = None,
        seeds: tuple[int, ...] = SEEDS, log=print) -> dict:
    """Tuning, selection, seed refits and diagnostics. Returns the metrics dict
    (with the selected candidate's per-seed validation probabilities under
    'selected_proba', which the caller saves outside results/)."""
    grids = grids or TRIAL_GRIDS
    digests = input_hashes(inputs, y_tr, y_va)
    candidates: dict[str, dict] = {}
    for readout, input_name in CANDIDATES:
        trials = []
        for params in grids[readout]:
            r = fit_and_score(readout, input_name, params, TUNING_SEED, inputs, y_tr, y_va, n_jobs,
                              cache_dir, data_hash, input_hash=digests[input_name])
            log("  trial " + _short(r))
            trials.append(r)
        b = best_trial(trials)
        candidates[candidate_key(readout, input_name)] = {
            "readout": readout, "input": input_name, "trials": trials, "best_trial": b, "best": trials[b],
        }
    selected = select_candidate(candidates)
    log(f"Selected rule baseline: {selected}")

    selected_proba: list[np.ndarray] = []
    for key, cand in candidates.items():
        if not (all_seeds or key == selected):
            continue
        runs = []
        for seed in seeds:
            r = fit_and_score(cand["readout"], cand["input"], cand["best"]["params"], seed, inputs, y_tr, y_va,
                              n_jobs, cache_dir, data_hash, keep_proba=key == selected,
                              input_hash=digests[cand["input"]])
            log("  seed " + _short(r))
            if key == selected:
                selected_proba.append(r.pop("proba"))
            runs.append(r)
        f1s = np.array([r["validation"]["macro_f1"] for r in runs])
        cand["seeds"] = {
            "seeds": list(seeds),
            "macro_f1_per_seed": f1s.tolist(),
            "macro_f1_mean": float(f1s.mean()),
            "macro_f1_sd": float(f1s.std(ddof=1)) if len(f1s) > 1 else 0.0,
            "runs": runs,
        }
        for metric in ("balanced_accuracy", "cohen_kappa"):
            cand["seeds"][f"{metric}_mean"] = float(np.mean([r["validation"][metric] for r in runs]))
        cand["seeds"]["per_class_f1_mean"] = {
            name: float(np.mean([r["validation"]["per_class_f1"][name] for r in runs])) for name in W.ACTIVITY_CLASSES
        }

    diag = {}
    if diagnostics:
        sel = candidates[selected]
        for input_name in ("movement_only", "time_only"):
            r = fit_and_score(sel["readout"], input_name, sel["best"]["params"], TUNING_SEED, inputs, y_tr, y_va,
                              n_jobs, cache_dir, data_hash, input_hash=digests[input_name])
            log("  diagnostic " + _short(r))
            diag[input_name] = r
    return {"candidates": candidates, "selected": selected, "diagnostics": diag, "selected_proba": np.stack(selected_proba) if selected_proba else None}


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

def _f(v, digits: int = 3) -> str:
    return "n/a" if v is None else f"{v:.{digits}f}"


def _params(p: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in p.items())


def grid_edge_notes(cands: dict) -> list[str]:
    """Report lines: where each best trial sits in its pre-declared grid, and
    the RFF scaling caveat. Disclosure only; the grids are not changed."""
    edges = []
    for key, c in cands.items():
        grid = TRIAL_GRIDS[c["readout"]]
        where = []
        for name, value in c["best"]["params"].items():
            values = [g[name] for g in grid if name in g]
            numeric = [v for v in values if isinstance(v, (int, float))]
            if len(set(map(str, values))) < 2 or not isinstance(value, (int, float)) or len(numeric) < len(values):
                continue
            if value == max(numeric):
                where.append(f"highest {name} ({value})")
            elif value == min(numeric):
                where.append(f"lowest {name} ({value})")
        edges.append(f"`{key}`: " + (", ".join(where) or "no numeric grid edge"))
    return [
        "Apart from the four C values of `logreg`, every grid has two values per parameter, so most best "
        "trials sit at an edge of their grid; a best trial at the least regularised end (highest C) or at the "
        "strongest weight decay may be bettered outside the grid. The grids were pre-declared and are not "
        "changed after seeing these results. Best trials: "
        + "; ".join(edges) + ".",
        "",
        f"The random Fourier features z(x) = sqrt(2/D) cos(...) with D = {RFF_DIM} go to the logistic "
        "regression unstandardised, so each column has a standard deviation of about 0.01-0.03 (at most "
        "1/sqrt(D) = 0.031). The same C therefore means a far stronger L2 penalty (roughly 1000 times) than on "
        "standardised inputs, and the RFF trials with C = 0.001 are close to useless. An off-grid check "
        "reported by an independent review on 2026-12-02 (`rff/features`, bandwidth 1.0, C = 100; not run by "
        "this script and not used for selection) gave validation macro-F1 0.388, below the selected 0.420, so "
        "the selection would not change. The RFF scaling is kept here because the candidates were "
        "pre-declared; for the frozen-encoder probes the random features should be standardised (or C "
        "rescaled) before this readout is reused.",
    ]


def build_report(m: dict) -> str:
    cands = m["candidates"]
    sel_key = m["selected"]
    sel = cands[sel_key]
    s = sel["seeds"]
    lines = [
        "# Rule baseline (validation people)",
        "",
        f"Trained on the labelled windows of the {m['people']['n_train']} training people "
        f"({m['windows']['train']:,} windows), scored on the {m['people']['n_validation']} validation people "
        f"({m['windows']['validation']:,} windows). WillettsSpecific2018, 10 classes, per window, no smoothing. "
        "Test people were not read.",
        "",
        f"**The rule baseline is `{sel_key}`** ({_params(sel['best']['params'])}): validation macro-F1 "
        f"{_f(s['macro_f1_mean'])} ± {_f(s['macro_f1_sd'])} (mean ± sd over seeds {s['seeds']}; per seed "
        + ", ".join(_f(v) for v in s["macro_f1_per_seed"]) + f"), balanced accuracy {_f(s['balanced_accuracy_mean'])}, "
        f"Cohen's kappa {_f(s['cohen_kappa_mean'])}.",
        "",
        "It was chosen as the best of eight candidates (four classifiers × two inputs) by validation macro-F1 "
        f"of its best of four pre-declared trials (seed {TUNING_SEED}). Validation people therefore chose both the "
        "trial and the candidate, so these scores are optimistic for the rule baseline; the test people will "
        "give the unbiased number.",
        "",
        "## The eight candidates",
        "",
        "| Candidate | Best trial | Macro-F1 (tuning seed) | Macro-F1, 5 seeds (mean ± sd) | Bal. acc. | Kappa | All four trials |",
        "|---|---|---|---|---|---|---|",
    ]
    for key, c in cands.items():
        seeds = c.get("seeds")
        five = f"{_f(seeds['macro_f1_mean'])} ± {_f(seeds['macro_f1_sd'])}" if seeds else "not run"
        trials = " / ".join(_f(t["validation"]["macro_f1"]) for t in c["trials"])
        mark = " **(selected)**" if key == sel_key else ""
        lines.append(f"| `{key}`{mark} | {_params(c['best']['params'])} | {_f(c['best']['validation']['macro_f1'])} | "
                     f"{five} | {_f(c['best']['validation']['balanced_accuracy'])} | "
                     f"{_f(c['best']['validation']['cohen_kappa'])} | {trials} |")
    lines += ["", "Trials in the order of `TRIAL_GRIDS` in `src/scripts/rule_baseline.py`. \"Macro-F1 (tuning seed)\", "
              f"\"Bal. acc.\" and \"Kappa\" are the best trial's validation scores at the tuning seed {TUNING_SEED}; "
              f"\"Macro-F1, 5 seeds\" is the mean ± sd over seeds {list(SEEDS)}, which include the tuning seed "
              "that chose the trial and the candidate. The `features` input has 39 columns: the 37 caption "
              "features plus 2 missing indicators (roll undefined, no rhythm); `indicators` has "
              f"{len(ALL_STATEMENTS)}.", ""]
    lines += ["## Grid edges and random-feature scaling (disclosure)", "",
              *grid_edge_notes(cands), ""]
    lines += ["## Per-class F1 of the rule baseline (mean over seeds)", "",
              "| Class | F1 | Validation windows | Validation people |", "|---|---|---|---|"]
    for name in W.ACTIVITY_CLASSES:
        lines.append(f"| {name} | {_f(s['per_class_f1_mean'][name])} | {m['validation_support'][name]['windows']:,} | "
                     f"{m['validation_support'][name]['people']} |")
    if m.get("diagnostics"):
        lines += ["", "## Diagnostics (reference rows, not candidates)", "",
                  f"The selected classifier and setting (`{sel['readout']}`, {_params(sel['best']['params'])}, "
                  f"seed {TUNING_SEED}) on other inputs:", "",
                  "| Input | Macro-F1 | Bal. acc. | Kappa |", "|---|---|---|---|"]
        names = {"movement_only": "Movement only (acceleration-magnitude caption features)",
                 "time_only": "Time only (hour of day)"}
        for k, r in m["diagnostics"].items():
            v = r["validation"]
            lines.append(f"| {names[k]} | {_f(v['macro_f1'])} | {_f(v['balanced_accuracy'])} | {_f(v['cohen_kappa'])} |")
    lines += ["", "## Notes", "",
              f"* Class imbalance: logistic regression, random features and the network use class-balanced "
              f"weights ({CLASS_WEIGHT}); the balanced forest undersamples per tree. Fixed, not tuned.",
              "* Undefined roll and rhythm features: training median plus one missing-indicator column per group.",
              "* Logistic regression has no random part, so its seeds give identical scores.",
              f"* Total run time {m['timing']['total_seconds'] / 60:.0f} min "
              f"(fits that were reused from the cache count with their original time in `metrics.json`).",
              ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--data-output-dir", default=str(DATA_OUTPUT_DIR))
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--selected-seeds-only", action="store_true",
                        help="refit only the selected candidate with all seeds")
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args(argv)

    start = time.time()
    started = dt.datetime.now(dt.timezone.utc)
    dp = DataProcessing(data_dir="data/capture24", split_dir="data/splits", processed_dir=pc.DEFAULT_PROCESSED_DIR)
    dp.load_percentiles(PERCENTILES_PATH)            # provenance + staleness checked
    train, val = load_train_validation(dp)
    inputs, input_info = build_inputs(train, val, dp)
    load_seconds = time.time() - start
    print(f"Loaded {len(train['y'])} training and {len(val['y'])} validation windows in {load_seconds:.0f}s", flush=True)

    split_path = Path("data/splits") / SPLIT_FILENAME
    hashes = {
        "split_file_sha256": file_sha256(split_path),
        "percentiles_sha256": file_sha256(PERCENTILES_PATH),
        "feature_params_hash": fc.feature_params_hash(),
        "window_params_hash": pc.params_hash(),
        "caption_rules_hash": caption_rules_hash(),
        "readouts_source_sha256": pc.source_sha256(Path(__file__).resolve().parents[1] / "readouts.py"),
        "rule_baseline_source_sha256": pc.source_sha256(__file__),
    }
    data_hash = hashlib.sha256(json.dumps({k: v for k, v in hashes.items() if "source" not in k},
                                          sort_keys=True).encode()).hexdigest()[:16]
    data_out = Path(args.data_output_dir)
    cache_dir = None if args.no_cache else data_out / "fits"

    result = run(inputs, train["y"], val["y"], n_jobs=args.n_jobs, cache_dir=cache_dir, data_hash=data_hash,
                 all_seeds=not args.selected_seeds_only, log=lambda s: print(s, flush=True))
    proba = result.pop("selected_proba")

    support = {}
    for k, name in enumerate(W.ACTIVITY_CLASSES):
        mask = val["y"] == k
        support[name] = {"windows": int(mask.sum()), "people": int(len(np.unique(val["person"][mask])))}
    fits = [t for c in result["candidates"].values() for t in c["trials"] + c.get("seeds", {}).get("runs", [])]
    fits += list(result["diagnostics"].values())
    metrics = {
        "description": "Rule baseline: 4 readouts x 2 inputs, 4 pre-declared trials each, selected on validation "
                       "people; selected candidate's best trial refitted with 5 seeds.",
        "people": {"n_train": len(train["pids"]), "n_validation": len(val["pids"]),
                   "train_pids": train["pids"], "validation_pids": val["pids"], "test_people_read": False},
        "windows": {"train": int(len(train["y"])), "validation": int(len(val["y"]))},
        "train_class_counts": {n: int(c) for n, c in zip(W.ACTIVITY_CLASSES, np.bincount(train["y"], minlength=N_CLASSES))},
        "validation_support": support,
        "design": {
            "inputs": input_info, "candidates": [candidate_key(r, i) for r, i in CANDIDATES],
            "trial_grids": TRIAL_GRIDS, "tuning_seed": TUNING_SEED, "seeds": list(SEEDS),
            "selection": "highest validation macro-F1 of the best trial (tuning seed); first on ties",
            "class_weight": CLASS_WEIGHT, "brf_fixed": BRF_BENCHMARK_PARAMS, "rff_dim": RFF_DIM,
            "mlp_fixed": {"epochs": MLP_EPOCHS, "batch": MLP_BATCH, "lr": MLP_LR, "optimizer": "AdamW",
                          "activation": "ReLU"},
            "all_candidates_refitted_with_all_seeds": not args.selected_seeds_only,
            "movement_features": list(MOVEMENT_FEATURES),
        },
        **result,
        "hashes": hashes,
        "percentiles_meta": {k: dp.percentiles_meta.get(k) for k in (
            "sha256", "feature_params_hash", "window_params_hash", "caption_rules_hash", "n_windows")},
        "package_versions": _versions(),
        "timing": {"load_seconds": round(load_seconds, 1),
                   "sum_fit_seconds": round(sum(f["fit_seconds"] for f in fits), 1),
                   "sum_predict_seconds": round(sum(f["predict_seconds"] for f in fits), 1),
                   "total_seconds": round(time.time() - start, 1),
                   "started_utc": started.isoformat(timespec="seconds"),
                   "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")},
        "git_commit": pc.git_commit(),
        "git_state": pc.git_state(),
    }
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out / "report.md").write_text(build_report(metrics), encoding="utf-8")
    data_out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        data_out / "validation_predictions.npz", proba=proba.astype(np.float32), seeds=np.array(SEEDS),
        y=val["y"], t=val["t"], person=val["person"], pids=np.array(val["pids"]),
        classes=np.array(W.ACTIVITY_CLASSES), candidate=np.array(result["selected"]),
        params=np.array(json.dumps(result["candidates"][result["selected"]]["best"]["params"])),
    )
    print(f"Wrote {out / 'report.md'}, {out / 'metrics.json'} and {data_out / 'validation_predictions.npz'} "
          f"in {time.time() - start:.0f}s")
    return 0


@functools.cache
def _versions() -> dict:
    from importlib.metadata import version

    return {name: version(name) for name in ("numpy", "scikit-learn", "imbalanced-learn", "torch")}


if __name__ == "__main__":
    sys.exit(main())
