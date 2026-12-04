"""Rule baseline: imputation, people guards, selection, a tiny end-to-end run."""

import json

import numpy as np
import pytest

import processed_cache as pc
import scripts.rule_baseline as rb
import windowing as W
from data_processing import ALL_STATEMENTS


def synthetic_features(n, rng, roll_nan=0.2, rhythm_nan=0.3, shift=0.0):
    f = rng.normal(size=(n, 37)).astype(np.float32) + shift
    f[:, 34:] = rng.random((n, 3)) < 0.3
    f[np.ix_(rng.random(n) < roll_nan, [20, 21, 22, 23, 29])] = np.nan
    f[np.ix_(rng.random(n) < rhythm_nan, [32, 33])] = np.nan
    return f


def test_imputer_fitted_on_training_only():
    rng = np.random.default_rng(0)
    train = synthetic_features(500, rng)
    val = synthetic_features(200, rng, shift=100.0)          # very different validation values
    imp = rb.FeatureImputer().fit(train)
    expected = np.nanmedian(train.astype(np.float64), axis=0)
    np.testing.assert_allclose(imp.median_, expected)
    out = imp.transform(val)
    assert out.shape == (200, 39) and not np.isnan(out).any()
    roll_undefined = np.isnan(val[:, 20])
    np.testing.assert_allclose(out[roll_undefined, 20], expected[20], rtol=1e-6)   # train median, not val
    np.testing.assert_array_equal(out[:, 37], roll_undefined)
    np.testing.assert_array_equal(out[:, 38], np.isnan(val[:, 32]))
    # refitting on validation would change the fill value: the imputer does not
    assert not np.allclose(rb.FeatureImputer().fit(val).median_[20], imp.median_[20])


def test_imputer_rejects_partial_groups():
    rng = np.random.default_rng(1)
    f = synthetic_features(50, rng, roll_nan=0, rhythm_nan=0)
    f[0, 20] = np.nan                                         # only part of the roll group
    with pytest.raises(ValueError, match="partly NaN"):
        rb.FeatureImputer().fit(f)


def test_hour_features():
    t = np.array([0, 6 * 3600, 12 * 3600 - 5], dtype=np.int64) * 1_000_000_000
    h = rb.hour_features(t)
    np.testing.assert_allclose(h[0], [np.sin(2 * np.pi * 5 / 86400), np.cos(2 * np.pi * 5 / 86400)], atol=1e-6)
    np.testing.assert_allclose(h[2], [0.0, -1.0], atol=1e-5)


@pytest.mark.parametrize("pid", ["P101", "P120", "P151"])
def test_refuses_test_people(tmp_path, pid):
    with pytest.raises(rb.TestPeopleError):
        rb.load_people(["P001", pid], processed_dir=tmp_path)
    with pytest.raises(rb.TestPeopleError):
        rb.check_development_pids([pid])


def test_refuses_people_listed_as_test_in_split(tmp_path):
    split = {"train": ["P001"], "validation": ["P002"], "test": ["P003"]}
    with pytest.raises(rb.TestPeopleError):
        rb.load_people(["P001", "P003"], processed_dir=tmp_path, split=split)


def _write_person(folder, pid, n, rng):
    X = rng.normal(size=(n, 300, 3)).astype(np.float32)
    y = rng.integers(-1, 10, size=n).astype(np.int8)
    ws = W.WindowSet(X=X, y=y, y_annomode=y.copy(), t=np.arange(n, dtype=np.int64) * 10**10,
                     purity=np.ones(n, np.float32), y_walmsley=np.zeros(n, np.int8))
    pc.save_processed(pid, ws, folder)
    return ws


def test_load_people_drops_unlabelled_and_reads_only_given_people(tmp_path):
    rng = np.random.default_rng(2)
    a = _write_person(tmp_path, "P001", 12, rng)
    _write_person(tmp_path, "P002", 9, rng)
    data = rb.load_people(["P001"], processed_dir=tmp_path)
    assert data["pids"] == ["P001"] and set(data["person"]) == {0}
    np.testing.assert_array_equal(data["y"], a.y[a.y >= 0])
    assert data["features"].shape == ((a.y >= 0).sum(), 37)


class _Split:
    def __init__(self, split):
        self.split = split

    def load_split(self):
        return self.split


def test_train_validation_disjoint_and_without_test(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(rb, "load_people", lambda pids, processed_dir, split: calls.append(list(pids)) or {})
    split = {"train": ["P001", "P002"], "validation": ["P003"], "test": [f"P{i}" for i in range(101, 152)]}
    rb.load_train_validation(_Split(split), tmp_path)
    assert calls == [["P001", "P002"], ["P003"]]
    assert not any(pc.is_test_pid(p) for c in calls for p in c)
    with pytest.raises(ValueError, match="overlap"):
        rb.load_train_validation(_Split({**split, "validation": ["P002"]}), tmp_path)
    with pytest.raises(rb.TestPeopleError):
        rb.load_train_validation(_Split({**split, "validation": ["P101"]}), tmp_path)


def _trial(f1, train_f1=None):
    out = {"validation": {"macro_f1": f1}}
    if train_f1 is not None:
        out["train"] = {"macro_f1": train_f1}
    return out


def test_selection_uses_validation_scores_only():
    trials = [_trial(0.3, train_f1=0.99), _trial(0.5, train_f1=0.1), _trial(0.5), _trial(0.2)]
    assert rb.best_trial(trials) == 1                         # first of the tied best; train scores ignored
    cands = {
        "a": {"best": _trial(0.40, train_f1=0.99), "seeds": {"macro_f1_mean": 0.9}},
        "b": {"best": _trial(0.45, train_f1=0.10), "seeds": {"macro_f1_mean": 0.1}},
        "c": {"best": _trial(0.45)},
    }
    assert rb.select_candidate(cands) == "b"


def test_trial_grids_are_predeclared():
    assert set(rb.TRIAL_GRIDS) == set(rb.READOUTS)
    assert all(len(g) == 4 for g in rb.TRIAL_GRIDS.values())
    assert len(rb.CANDIDATES) == 8
    assert rb.SEEDS == (0, 1, 2, 3, 4)
    assert rb.TRIAL_GRIDS["brf"][0] == {"min_samples_leaf": 1, "max_features": "sqrt"}   # the benchmark forest


class _FakeDP:
    def features_to_indicators_batch(self, features):
        out = np.zeros((len(features), len(ALL_STATEMENTS)), np.uint8)
        out[:, 0] = np.isnan(features[:, 20])
        out[:, 1] = features[:, 0] > 0
        return out


def test_tiny_end_to_end_run(tmp_path):
    rng = np.random.default_rng(3)
    n_tr, n_va = 400, 150
    y_tr, y_va = np.arange(n_tr) % 10, np.arange(n_va) % 10
    train = {"features": synthetic_features(n_tr, rng), "y": y_tr, "t": rng.integers(0, 10**14, n_tr)}
    val = {"features": synthetic_features(n_va, rng), "y": y_va, "t": rng.integers(0, 10**14, n_va)}
    train["features"][:, 12] += y_tr                           # a movement feature carries the class
    val["features"][:, 12] += y_va
    inputs, info = rb.build_inputs(train, val, _FakeDP())
    assert inputs["features"][0].shape == (n_tr, 39) and inputs["indicators"][0].shape == (n_tr, 175)
    assert inputs["movement_only"][0].shape == (n_tr, len(rb.MOVEMENT_FEATURES) + 1)
    grids = {
        "logreg": ({"C": 1e-3}, {"C": 1.0}),
        "rff": ({"bandwidth": 1.0, "C": 1.0, "dim": 32},),
        "brf": ({"n_estimators": 10},),
        "mlp": ({"hidden": 8, "epochs": 2, "batch": 64, "threads": 1},),
    }
    logs = []
    out = rb.run(inputs, y_tr, y_va, n_jobs=1, cache_dir=tmp_path / "fits", data_hash="x", grids=grids,
                 seeds=(0, 1), all_seeds=False, log=logs.append)
    assert out["selected"] in out["candidates"] and len(out["candidates"]) == 8
    best = max(c["best"]["validation"]["macro_f1"] for c in out["candidates"].values())
    assert out["candidates"][out["selected"]]["best"]["validation"]["macro_f1"] == best
    sel = out["candidates"][out["selected"]]
    assert sel["seeds"]["seeds"] == [0, 1] and out["selected_proba"].shape == (2, n_va, 10)
    assert sum("seeds" in c for c in out["candidates"].values()) == 1      # only the selected one
    # tuning seed refit reproduces the tuning trial
    assert sel["seeds"]["macro_f1_per_seed"][0] == sel["best"]["validation"]["macro_f1"]
    assert set(out["diagnostics"]) == {"movement_only", "time_only"}
    # the second run comes from the cache with identical scores
    again = rb.run(inputs, y_tr, y_va, n_jobs=1, cache_dir=tmp_path / "fits", data_hash="x", grids=grids,
                   seeds=(0, 1), all_seeds=False, log=lambda s: None)
    assert again["selected"] == out["selected"]
    np.testing.assert_array_equal(again["selected_proba"], out["selected_proba"])
    json.dumps({k: v for k, v in out.items() if k != "selected_proba"})       # serialisable


def test_score_has_all_classes():
    y = np.arange(20) % 10
    s = rb.score(y, y)
    assert s["macro_f1"] == 1.0 and set(s["per_class_f1"]) == set(W.ACTIVITY_CLASSES)


def test_score_matches_sklearn_with_pinned_labels():
    import warnings

    from sklearn import metrics

    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 8, 5000)                 # classes 8, 9 absent from the truth
    y_pred = np.where(rng.random(5000) < 0.6, y_true, rng.integers(0, 10, 5000))
    s = rb.score(y_true, y_pred)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected_bacc = metrics.balanced_accuracy_score(y_true, y_pred)
    assert s["balanced_accuracy"] == expected_bacc
    assert s["cohen_kappa"] == metrics.cohen_kappa_score(y_true, y_pred)
    # pinned labels: predicting only one class still gives a defined score
    one = rb.score(y_true, np.zeros_like(y_true))
    assert one["cohen_kappa"] == 0.0 and 0 < one["balanced_accuracy"] < 1


def test_fit_cache_key_covers_inputs_code_and_versions(monkeypatch):
    rng = np.random.default_rng(0)
    X_tr, X_va = rng.normal(size=(50, 4)).astype(np.float32), rng.normal(size=(20, 4)).astype(np.float32)
    y_tr, y_va = np.arange(50) % 3, np.arange(20) % 3
    base = rb.array_digest(X_tr, X_va, y_tr, y_va)
    changed = X_tr.copy()
    changed[3, 1] += 1e-3
    assert rb.array_digest(changed, X_va, y_tr, y_va) != base
    assert rb.array_digest(X_tr.astype(np.float64), X_va, y_tr, y_va) != base
    assert rb.array_digest(X_tr, X_va, y_tr, y_va[::-1].copy()) != base
    key = rb._fit_id("logreg", "features", {"C": 1.0}, 0, "d", base)
    assert key == rb._fit_id("logreg", "features", {"C": 1.0}, 0, "d", base)
    assert key != rb._fit_id("logreg", "features", {"C": 1.0}, 0, "d", rb.array_digest(changed, X_va, y_tr, y_va))
    monkeypatch.setattr(rb, "fit_code_digest", lambda: "other code")
    assert key != rb._fit_id("logreg", "features", {"C": 1.0}, 0, "d", base)
    monkeypatch.undo()
    monkeypatch.setattr(rb, "_versions", lambda: {"scikit-learn": "0.0"})
    assert key != rb._fit_id("logreg", "features", {"C": 1.0}, 0, "d", base)


def test_fit_code_digest_covers_score(monkeypatch):
    before = rb.fit_code_digest()
    monkeypatch.setattr(rb, "score", lambda y_true, y_pred: {})
    assert rb.fit_code_digest() != before


def test_cache_misses_when_inputs_change(tmp_path):
    rng = np.random.default_rng(1)
    X_tr, X_va = rng.normal(size=(60, 3)).astype(np.float32), rng.normal(size=(30, 3)).astype(np.float32)
    y_tr, y_va = np.arange(60) % 3, np.arange(30) % 3
    args = ("logreg", "features", {"C": 1.0}, 0)
    first = rb.fit_and_score(*args, {"features": (X_tr, X_va)}, y_tr, y_va, 1, tmp_path, "d")
    again = rb.fit_and_score(*args, {"features": (X_tr, X_va)}, y_tr, y_va, 1, tmp_path, "d")
    other = rb.fit_and_score(*args, {"features": (X_tr + 1, X_va)}, y_tr, y_va, 1, tmp_path, "d")
    assert not first["from_cache"] and again["from_cache"] and not other["from_cache"]


def test_report_discloses_seed_columns_and_grid_edges():
    cands = {}
    for readout, input_name in rb.CANDIDATES:
        trial = {"params": rb.TRIAL_GRIDS[readout][-1], "validation": {"macro_f1": 0.3, "balanced_accuracy": 0.4,
                                                                      "cohen_kappa": 0.2}}
        cands[rb.candidate_key(readout, input_name)] = {
            "readout": readout, "input": input_name, "trials": [trial] * 4, "best": trial,
            "seeds": {"seeds": [0, 1, 2, 3, 4], "macro_f1_mean": 0.3, "macro_f1_sd": 0.0,
                      "macro_f1_per_seed": [0.3] * 5, "balanced_accuracy_mean": 0.4, "cohen_kappa_mean": 0.2,
                      "per_class_f1_mean": {n: 0.3 for n in W.ACTIVITY_CLASSES}}}
    m = {"candidates": cands, "selected": "brf/features", "people": {"n_train": 80, "n_validation": 20},
         "windows": {"train": 10, "validation": 5},
         "validation_support": {n: {"windows": 1, "people": 1} for n in W.ACTIVITY_CLASSES},
         "diagnostics": {}, "timing": {"total_seconds": 60}}
    report = rb.build_report(m)
    assert "which include the tuning seed" in report and "39 columns" in report
    assert "`logreg/features`: highest C (1.0)" in report
    assert "`mlp/features`: highest hidden (512), highest weight_decay (0.1)" in report
    assert "unstandardised" in report and "0.388" in report
