"""Guards of the one-time benchmark reproduction (no real data needed).

Every test runs with the script's fixed paths (access log, results folder)
moved to tmp_path and with the data-reading and official-code entry points
replaced by functions that fail, so no test can compute anything on the real
test people even if a guard regresses.
"""

import json

import numpy as np
import pytest

import scripts.benchmark_reproduction as br
import scripts.preprocess as preprocess
from conftest import REAL_DATA_DIR


class ForbiddenCall(RuntimeError):
    pass


def _forbidden(*args, **kwargs):
    raise ForbiddenCall("tests must not load data or the official code in benchmark_reproduction")


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Fixed paths -> tmp_path; data and official-code entry points -> failing stubs."""
    out = tmp_path / "results" / "benchmark_reproduction"
    out.mkdir(parents=True)
    log = tmp_path / "TEST_ACCESS_LOG.md"
    log.write_text("# Test-people access log\n")
    monkeypatch.setattr(br, "FIXED_OUT_DIR", out)
    monkeypatch.setattr(br, "TEST_ACCESS_LOG", log)
    monkeypatch.setattr(br, "benchmark_inputs", _forbidden)
    monkeypatch.setattr(br, "gather", _forbidden)
    monkeypatch.setattr(br.ob, "load_official", _forbidden)
    return {"out": out, "log": log, "data": tmp_path / "no-data", "cache": tmp_path / "no-cache"}


def final(isolated, *extra):
    return br.main(["--mode", "final", "--out-dir", str(isolated["out"]), "--data-dir", str(isolated["data"]),
                    "--dev-feature-cache", str(isolated["cache"]), *extra])


def test_final_refuses_when_metrics_exist(isolated):
    (isolated["out"] / br.FINAL_NAME).write_text("{}")
    (isolated["out"] / br.DRY_NAME).write_text("{}")
    assert final(isolated, "--include-test") == 2


def test_final_requires_dry_run(isolated):
    assert final(isolated, "--include-test") == 2


def test_final_requires_explicit_test_opt_in(isolated):
    (isolated["out"] / br.DRY_NAME).write_text("{}")
    with pytest.raises(preprocess.TestParticipantError):
        final(isolated)


def test_guards_pass_only_with_all_conditions_met(isolated):
    # Sanity check of the stubs: with every guard satisfied the script gets as
    # far as loading the official code, which the stub refuses.
    (isolated["out"] / br.DRY_NAME).write_text("{}")
    assert br.final_run_refusals(isolated["out"]) == []
    with pytest.raises(ForbiddenCall):
        final(isolated, "--include-test")


def test_final_run_writes_lock_before_reading_and_lock_blocks_rerun(isolated, capsys):
    (isolated["out"] / br.DRY_NAME).write_text("{}")
    lock = isolated["out"] / br.FINAL_LOCK_NAME
    assert not lock.exists()
    with pytest.raises(ForbiddenCall):               # stops at the official code, after the lock
        final(isolated, "--include-test")
    assert lock.exists() and "started_utc" in json.loads(lock.read_text())
    assert any("already been started" in r for r in br.final_run_refusals(isolated["out"]))
    assert final(isolated, "--include-test") == 2
    assert "already been started" in capsys.readouterr().out


def test_lock_is_written_exclusively(isolated):
    br.write_final_lock()
    with pytest.raises(FileExistsError):
        br.write_final_lock()


def test_lock_not_written_without_opt_in(isolated):
    (isolated["out"] / br.DRY_NAME).write_text("{}")
    with pytest.raises(preprocess.TestParticipantError):
        final(isolated)
    assert not (isolated["out"] / br.FINAL_LOCK_NAME).exists()


def test_access_log_entry_blocks_final_run(isolated, capsys):
    (isolated["out"] / br.DRY_NAME).write_text("{}")
    isolated["log"].write_text("# log\n\n## 2026-12-01 - benchmark forest reproduction (the only pre-final use)\n")
    assert final(isolated, "--include-test") == 2
    assert "one-time use is spent" in capsys.readouterr().out


def test_other_out_dir_does_not_bypass_guard(isolated, tmp_path):
    # metrics.json in the fixed folder blocks the run even if --out-dir points elsewhere
    (isolated["out"] / br.FINAL_NAME).write_text("{}")
    (isolated["out"] / br.DRY_NAME).write_text("{}")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / br.DRY_NAME).write_text("{}")
    assert br.main(["--mode", "final", "--include-test", "--out-dir", str(elsewhere)]) == 2
    (isolated["out"] / br.FINAL_NAME).unlink()
    reasons = br.final_run_refusals(elsewhere)
    assert any("--out-dir must be" in r for r in reasons)


def test_missing_access_log_blocks_final_run(isolated):
    (isolated["out"] / br.DRY_NAME).write_text("{}")
    isolated["log"].unlink()
    assert any("missing" in r for r in br.final_run_refusals(isolated["out"]))


def test_no_force_flag():
    with pytest.raises(SystemExit):
        br.main(["--mode", "final", "--include-test", "--force"])


def test_real_paths_refuse_final_mode(monkeypatch):
    # M1 guard: the real access log logs the one-time run, so final mode on the
    # real default paths refuses before touching any data (the stubs above
    # would raise ForbiddenCall otherwise).
    monkeypatch.setattr(br, "FIXED_OUT_DIR", br.REPO_ROOT / br.OUT_DIR)
    monkeypatch.setattr(br, "TEST_ACCESS_LOG", br.REPO_ROOT / "TEST_ACCESS_LOG.md")
    if not (br.REPO_ROOT / "TEST_ACCESS_LOG.md").exists():
        pytest.skip("no access log in this checkout")
    assert br.main(["--mode", "final", "--include-test"]) == 2


def test_real_test_people_files_are_unreadable_in_tests():
    import windowing as W

    assert W.read_recording.__name__ == "guarded_read_recording"
    # a non-existent file name: if the guard ever regressed this fails with
    # FileNotFoundError instead of reading data
    with pytest.raises(RuntimeError, match="never read the real test participant"):
        W.read_recording(REAL_DATA_DIR / "P101.csv", include_test=True)


def test_test_people_are_never_cached(tmp_path):
    res = {"pid": "P120", "t": np.zeros(1, np.int64), "y": np.zeros(1, np.int8), "features": np.zeros((1, 2)),
           "walmsley": np.zeros(1), "y_annomode": np.zeros(1, np.int8), "feature_names": ["a", "b"], "n_windows_all": 1, "walmsley_names": ["x"]}
    cache = tmp_path / "cache"
    with pytest.raises(ValueError):
        br.save_dev_cached(res, cache, "abc")
    assert not cache.exists()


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


def test_final_refuses_annomode_rule(isolated):
    assert final(isolated, "--include-test", "--label-rule", "annomode") == 2


def test_annomode_rule_drops_mostly_unannotated_windows():
    part = {"pid": "P001", "t": np.arange(3), "y": np.array([1, 2, 3], np.int8),
            "y_annomode": np.array([1, -1, 4], np.int8), "features": np.arange(6.0).reshape(3, 2),
            "walmsley": np.array([0, 1, 2]), "feature_names": ["a", "b"], "n_windows_all": 9, "walmsley_names": ["w"]}
    (out,) = br.apply_label_rule([part], "annomode")
    np.testing.assert_array_equal(out["y"], [1, 4])
    np.testing.assert_array_equal(out["features"], [[0.0, 1.0], [4.0, 5.0]])
    assert out["n_windows_all"] == 9
    assert br.apply_label_rule([part], "benchmark")[0] is part


def test_final_refuses_other_seed(isolated):
    assert final(isolated, "--include-test", "--seed", "1") == 2


def test_progress_line_hides_test_people_counts():
    dev = br.progress_line({"pid": "P007", "y": np.zeros(123)}, 1, 2, 3.0)
    assert "P007" in dev and "123" in dev
    test = br.progress_line({"pid": "P133", "y": np.zeros(4567)}, 2, 51, 3.0)
    assert "P133" not in test and "4567" not in test
