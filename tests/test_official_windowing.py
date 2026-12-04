"""Our cached windows vs the OFFICIAL CAPTURE-24 prepare_data.make_windows.

Independent of our windowing/label code: the official side runs the unchanged
benchmark code from third_party/capture24/. Skips without that code, the raw
data or our cache.
"""

import importlib.util

import pytest

from conftest import REAL_DATA_DIR, ROOT

import official_benchmark as ob
import processed_cache as pc

PROCESSED_DIR = ROOT / "data" / "processed"
PIDS = ("P003", "P077")   # P077 has a long recording gap


def _skip_unless_available(pid: str) -> None:
    if not ob.is_available():
        pytest.skip(f"official CAPTURE-24 code not in {ob.DEFAULT_THIRD_PARTY_DIR}")
    if importlib.util.find_spec("statsmodels") is None:
        pytest.skip("statsmodels (needed by the official features.py import) not installed")
    if not (REAL_DATA_DIR / f"{pid}.csv.gz").exists():
        pytest.skip(f"raw file for {pid} not found")
    if not pc.is_up_to_date(pid, PROCESSED_DIR):
        pytest.skip(f"no up-to-date cache for {pid}")


@pytest.mark.data
@pytest.mark.parametrize("pid", PIDS)
def test_cache_matches_official_windows(pid):
    _skip_unless_available(pid)
    from scripts.check_against_official import compare_participant

    result = compare_participant(pid, REAL_DATA_DIR, PROCESSED_DIR, ob.load_official())
    assert result["n_official_windows"] == result["n_our_labelled_windows"]
    assert result["start_times_identical"]
    assert result["n_label_mismatches"] == 0
    assert result["exact_agreement"], result


@pytest.mark.data
def test_official_features_bit_identical_on_our_windows():
    pid = "P003"
    _skip_unless_available(pid)
    from scripts.check_against_official import compare_participant

    result = compare_participant(pid, REAL_DATA_DIR, PROCESSED_DIR, ob.load_official(), check_features=True)
    feats = result["features"]
    assert feats["bit_identical"], feats
    assert feats["n_windows"] == result["n_official_windows"] and feats["n_features"] == 32


def test_feature_check_refuses_test_people():
    from scripts.preprocess import TestParticipantError
    from scripts.check_against_official import compare_features

    with pytest.raises(TestParticipantError):
        compare_features("P101", REAL_DATA_DIR, official=None, off={})


def test_rf_settings_are_read_without_importing(tmp_path):
    rf = tmp_path / "rf.py"
    rf.write_text("import hyperopt\nDEFAULT_ATTRIBUTES = {'n_estimators': 3000, 'replacement': True}\n")
    assert ob.rf_default_attributes(rf) == {"n_estimators": 3000, "replacement": True}


def test_refuses_test_people():
    from scripts.preprocess import TestParticipantError
    from scripts.check_against_official import main

    with pytest.raises(TestParticipantError):
        main(["--pids", "P101"])


class _NoOfficialCode:
    """Stand-in whose every attribute access fails: the guards must refuse first."""

    def __getattr__(self, name):
        raise AssertionError(f"official code touched ({name}) before the test-person guard")


@pytest.mark.parametrize("pid", ["P101", "P133", "P151"])
def test_official_windows_refuses_test_people(pid):
    from scripts.preprocess import TestParticipantError
    from scripts.check_against_official import official_windows

    with pytest.raises(TestParticipantError):
        official_windows(pid, REAL_DATA_DIR, _NoOfficialCode())


@pytest.mark.parametrize("pid", ["P101", "P151"])
def test_compare_participant_refuses_test_people(pid, tmp_path):
    from scripts.preprocess import TestParticipantError
    from scripts.check_against_official import compare_participant

    with pytest.raises(TestParticipantError):
        compare_participant(pid, REAL_DATA_DIR, tmp_path, _NoOfficialCode(), check_features=True)


def test_official_windows_refuses_malformed_ids():
    from scripts.check_against_official import official_windows

    with pytest.raises(ValueError):
        official_windows("p101", REAL_DATA_DIR, _NoOfficialCode())


@pytest.mark.parametrize("name", ["P101.csv.gz", "p120.csv.gz", "P151.CSV.GZ"])
def test_tests_cannot_read_real_test_files_with_pandas(name):
    import pandas as pd

    with pytest.raises(RuntimeError, match="never read the real test participant"):
        pd.read_csv(REAL_DATA_DIR / name)


def test_tests_cannot_load_real_test_files_with_official_code():
    if not ob.is_available():
        pytest.skip(f"official CAPTURE-24 code not in {ob.DEFAULT_THIRD_PARTY_DIR}")
    official = ob.load_official()
    assert official.prepare_data.load_data.__name__ == "guarded_load_data"
    with pytest.raises(RuntimeError, match="never read the real test participant"):
        official.prepare_data.load_data(REAL_DATA_DIR / "P101.csv.gz")


def test_test_file_guard_sees_through_symlinks_and_relative_paths(tmp_path, monkeypatch):
    from conftest import real_test_pid_of_path

    link = tmp_path / "harmless.csv.gz"
    link.symlink_to(REAL_DATA_DIR / "P110.csv.gz")      # dangling is fine: nothing is opened
    assert real_test_pid_of_path(link) == "P110"
    monkeypatch.chdir(REAL_DATA_DIR.parent if REAL_DATA_DIR.parent.exists() else tmp_path)
    if REAL_DATA_DIR.parent.exists():
        assert real_test_pid_of_path(f"{REAL_DATA_DIR.name}/P101.csv.gz") == "P101"
    assert real_test_pid_of_path(tmp_path / "P101.csv.gz") is None       # synthetic files stay readable
    assert real_test_pid_of_path(REAL_DATA_DIR / "P100.csv.gz") is None
