"""Synthetic-signal checks of the caption features (ported from
DataValidator.validate_feature_unit_tests)."""

import numpy as np

from data_validation import DataValidator

FS = 30
SHAPE = (300, 3)


def still_window() -> np.ndarray:
    window = np.zeros(SHAPE, dtype=np.float32)
    window[:, 2] = 1.0
    return window


def test_stillness(dp):
    features = dp.compute_caption_features(still_window())
    assert features[34] == 1.0                              # still period
    assert features[36] == 0.0                              # not rhythmic
    assert np.isclose(features[13], 0.0, atol=1e-5)         # variability of overall movement


def test_angle_change(dp):
    window = np.zeros(SHAPE, dtype=np.float32)
    window[:150, 2] = 1.0
    window[150:, 1] = 1.0                                   # 90-degree pitch change midway
    features = dp.compute_caption_features(window)
    assert features[35] == 1.0


def test_no_angle_change_when_still(dp):
    assert dp.compute_caption_features(still_window())[35] == 0.0


def test_rhythmic_movement(dp):
    t = np.arange(300) / FS
    window = np.zeros(SHAPE, dtype=np.float32)
    window[:, 2] = (1.0 + 0.5 * np.sin(2 * np.pi * 1.5 * t)).astype(np.float32)
    features = dp.compute_caption_features(window)
    assert features[36] == 1.0
    assert 1.4 <= features[32] <= 1.6                       # dominant frequency (Hz)
    assert features[33] > 0.3                               # power share
    assert features[34] == 0.0                              # not still


def test_shape_dtype_finite(dp):
    rng = np.random.default_rng(0)
    for window in [still_window(), rng.normal(size=SHAPE).astype(np.float32)]:
        features = dp.compute_caption_features(window)
        assert features.shape == (37,)
        assert features.dtype == np.float32
        assert np.all(np.isfinite(features))


def test_statistical_feature_consistency(dp):
    rng = np.random.default_rng(1)
    features = dp.compute_caption_features(rng.normal(0, 0.3, size=SHAPE).astype(np.float32))
    for ch in range(6):
        mean, std, low, high = features[ch * 4: ch * 4 + 4]
        assert std >= 0 and low <= mean + 1e-5 and mean <= high + 1e-5
    assert set(features[34:]) <= {0.0, 1.0}


def test_validator_feature_unit_tests_pass(data_dir, split_dir):
    res = DataValidator(data_dir=str(data_dir), split_dir=str(split_dir)).validate_feature_unit_tests()
    assert res.all_passed
