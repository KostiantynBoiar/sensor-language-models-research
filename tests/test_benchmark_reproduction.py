"""Guards of the one-time benchmark reproduction (no real data needed)."""

import json

import numpy as np
import pandas as pd
import pytest

import scripts.benchmark_reproduction as br
import preprocess


def test_final_refuses_when_metrics_exist(tmp_path):
    (tmp_path / br.FINAL_NAME).write_text("{}")
    (tmp_path / br.DRY_NAME).write_text("{}")
    assert br.main(["--mode", "final", "--include-test", "--out-dir", str(tmp_path)]) == 2


def test_final_requires_dry_run(tmp_path):
    assert br.main(["--mode", "final", "--include-test", "--out-dir", str(tmp_path)]) == 2


def test_final_requires_explicit_test_opt_in(tmp_path):
    (tmp_path / br.DRY_NAME).write_text("{}")
    with pytest.raises(preprocess.TestParticipantError):
        br.main(["--mode", "final", "--out-dir", str(tmp_path)])


def test_test_people_are_never_cached(tmp_path):
    res = {"pid": "P120", "t": np.zeros(1, np.int64), "y": np.zeros(1, np.int8), "features": np.zeros((1, 2)),
           "walmsley": np.zeros(1), "y_annomode": np.zeros(1, np.int8), "feature_names": ["a", "b"], "n_windows_all": 1, "walmsley_names": ["x"]}
    with pytest.raises(ValueError):
        br.save_dev_cached(res, tmp_path, "abc")
    assert not any(tmp_path.iterdir())


def test_dev_cache_round_trip(tmp_path):
    res = {"pid": "P007", "t": np.arange(3, dtype=np.int64), "y": np.array([0, 1, 5], np.int8),
           "features": np.random.default_rng(0).normal(size=(3, 4)), "walmsley": np.array([0, 3, 1]),
           "y_annomode": np.array([0, -1, 5], np.int8),
           "feature_names": ["a", "b", "c", "d"], "n_windows_all": 5, "walmsley_names": ["l", "m", "s", "z"]}
    br.save_dev_cached(res, tmp_path, "abc")
    back = br.load_dev_cached("P007", tmp_path, "abc")
    assert back["feature_names"] == res["feature_names"] and back["n_windows_all"] == 5
    np.testing.assert_array_equal(back["features"], res["features"])
    assert br.load_dev_cached("P007", tmp_path, "other-commit") is None


def test_score_reports_requested_metrics_only():
    y_true = np.array(["sleep", "sleep", "walking", "sitting"])
    y_pred = np.array(["sleep", "walking", "walking", "sitting"])
    out = br.score(y_true, y_pred)
    assert set(out) == {"macro_f1", "cohen_kappa", "mcc_phi", "accuracy", "per_class"}
    assert out["accuracy"] == 0.75
    assert out["per_class"]["sleep"]["support"] == 2
    json.dumps(out)


def test_final_refuses_annomode_rule(tmp_path):
    assert br.main(["--mode", "final", "--include-test", "--label-rule", "annomode", "--out-dir", str(tmp_path)]) == 2


def test_annomode_rule_drops_mostly_unannotated_windows():
    part = {"pid": "P001", "t": np.arange(3), "y": np.array([1, 2, 3], np.int8),
            "y_annomode": np.array([1, -1, 4], np.int8), "features": np.arange(6.0).reshape(3, 2),
            "walmsley": np.array([0, 1, 2]), "feature_names": ["a", "b"], "n_windows_all": 9, "walmsley_names": ["w"]}
    (out,) = br.apply_label_rule([part], "annomode")
    np.testing.assert_array_equal(out["y"], [1, 4])
    np.testing.assert_array_equal(out["features"], [[0.0, 1.0], [4.0, 5.0]])
    assert out["n_windows_all"] == 9
    assert br.apply_label_rule([part], "benchmark")[0] is part


def test_final_refuses_other_seed(tmp_path):
    assert br.main(["--mode", "final", "--include-test", "--seed", "1", "--out-dir", str(tmp_path)]) == 2
