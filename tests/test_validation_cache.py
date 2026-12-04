"""Validator steps 1 and 3 on a synthetic preprocessing cache."""

import numpy as np
import pytest

import scripts.preprocess as preprocess
from scripts.data_validation import DataValidator
from test_preprocess import SLEEP, WALK, write_recording


@pytest.fixture
def validator(data_dir, split_dir):
    write_recording(data_dir / "P001.csv.gz", [SLEEP] * 2500 + [None] * 1500 + [WALK] * 2000)
    processed = data_dir.parent / "processed"
    preprocess.main(["--data-dir", str(data_dir), "--processed-dir", str(processed),
                     "--workers", "1", "--pids", "P001"])
    return DataValidator(data_dir=str(data_dir), split_dir=str(split_dir))


def test_step1_cache_and_raw_comparison(validator):
    res = validator.validate_windowing_alignment("P001", compare_raw=True)
    assert res.windows_inspected == 6
    assert res.annotated_windows == 5 and res.unannotated_windows == 1
    assert res.timestamps_ok and res.all_window_properties_passed
    assert res.raw_windows_match and res.raw_labels_match
    assert res.raw_signal_max_abs_diff < 1e-5
    assert 0 < res.label_rule_agreement <= 1


def test_step1_refuses_test_people_for_raw(validator):
    with pytest.raises(ValueError, match="test participant"):
        validator.validate_windowing_alignment("P120", compare_raw=True)


def test_step3_numerical_health(validator):
    res = validator.validate_signal_numerical_health(["P001"])
    assert res.total_windows_checked == 6
    assert res.all_valid


def test_class_distribution_from_cache(validator):
    res = validator.validate_class_distribution(["P001"])
    assert res.counts_per_class["sleep"] == 3 and res.counts_per_class["walking"] == 2
    assert res.total_windows == 5


def test_window_properties_label_index(validator):
    window = np.zeros((300, 3), np.float32)
    assert validator.validate_window_properties(window, -1).all_valid
    assert not validator.validate_window_properties(window, 10).all_valid
