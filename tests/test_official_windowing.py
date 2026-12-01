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


def test_rf_settings_are_read_without_importing(tmp_path):
    rf = tmp_path / "rf.py"
    rf.write_text("import hyperopt\nDEFAULT_ATTRIBUTES = {'n_estimators': 3000, 'replacement': True}\n")
    assert ob.rf_default_attributes(rf) == {"n_estimators": 3000, "replacement": True}


def test_refuses_test_people():
    from preprocess import TestParticipantError
    from scripts.check_against_official import main

    with pytest.raises(TestParticipantError):
        main(["--pids", "P101"])
