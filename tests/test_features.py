"""Synthetic-signal checks of the caption features (ported from
DataValidator.validate_feature_unit_tests)."""

import numpy as np

from scripts.data_validation import DataValidator
import caption_features as cf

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
    assert np.isclose(features[13], 0.0, atol=1e-5)         # variability of acceleration magnitude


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
        nan = set(np.flatnonzero(np.isnan(features)))
        assert nan <= set(cf.RHYTHM_FEATURES) | set(cf.ROLL_FEATURES)   # undefined, never inf
        assert np.isfinite(features[~np.isnan(features)]).all()


def test_statistical_feature_consistency(dp):
    rng = np.random.default_rng(1)
    features = dp.compute_caption_features(rng.normal(0, 0.3, size=SHAPE).astype(np.float32))
    for ch in range(5):
        mean, std, low, high = features[ch * 4: ch * 4 + 4]
        assert std >= 0 and low <= mean + 1e-5 and mean <= high + 1e-5
    mean, std, low, high = features[20:24]                   # roll: circular, deviations
    assert std >= 0 and low <= 0 <= high and -180 <= low and high < 180
    assert cf.ROLL_MEAN_BRANCH_DEG <= mean < cf.ROLL_MEAN_BRANCH_DEG + 360
    assert set(features[34:]) <= {0.0, 1.0}


def test_validator_feature_unit_tests_pass(data_dir, split_dir):
    res = DataValidator(data_dir=str(data_dir), split_dir=str(split_dir)).validate_feature_unit_tests()
    assert res.all_passed


# --- definitions on signals with known answers ------------------------------ #

import pytest  # noqa: E402


T = np.arange(300) / FS


def from_gravity(gx, gy, gz) -> np.ndarray:
    return np.tile(np.array([gx, gy, gz], dtype=np.float32), (300, 1))


def movement_window(movement: np.ndarray) -> np.ndarray:
    """Window whose |a| - 1 equals movement (all acceleration along z)."""
    window = np.zeros(SHAPE, dtype=np.float32)
    window[:, 2] = 1.0 + movement
    return window


def test_static_tilt_angles_in_degrees(dp):
    angle = np.radians(30)
    features = dp.compute_caption_features(from_gravity(0.0, np.sin(angle), np.cos(angle)))
    assert features[16] == pytest.approx(30.0, abs=0.05)     # mean pitch, degrees
    assert features[20] == pytest.approx(0.0, abs=0.05)      # mean roll
    features = dp.compute_caption_features(from_gravity(-np.sin(angle), 0.0, np.cos(angle)))
    assert features[20] == pytest.approx(30.0, abs=0.05)
    assert features[17] < 0.01 and features[21] < 0.01       # no angle variability


def test_angles_use_gravity_not_raw_signal(dp):
    # Fast 5 Hz shaking along x on top of a level wrist: raw-signal pitch/roll
    # would swing; the 0.5 Hz gravity component stays level.
    window = from_gravity(0.0, 0.0, 1.0)
    window[:, 0] += (0.5 * np.sin(2 * np.pi * 5 * T)).astype(np.float32)
    features = dp.compute_caption_features(window)
    assert features[21] < 2.0          # roll std (degrees) small
    assert features[35] == 0.0         # no angle shift


def test_linear_ramp_slope_per_second(dp):
    window = from_gravity(0.0, 0.0, 1.0)
    window[:, 0] = (0.02 * T).astype(np.float32)             # 0.02 g per second
    features = dp.compute_caption_features(window)
    assert features[24] == pytest.approx(0.02, rel=1e-3)
    assert features[25] == pytest.approx(0.0, abs=1e-6)


def test_slow_rotation_angle_event_and_pitch_trend(dp):
    theta = np.radians(90) * T / 10                          # 0 -> 90 degrees over the window
    window = np.stack([np.zeros(300), np.sin(theta), np.cos(theta)], axis=1).astype(np.float32)
    features = dp.compute_caption_features(window)
    assert features[35] == 1.0
    assert features[28] == pytest.approx(9.0, rel=0.05)      # pitch trend, degrees per second
    assert features[19] - features[18] > 80                  # pitch range


def test_small_rotation_no_angle_event(dp):
    theta = np.radians(20) * T / 10
    window = np.stack([np.zeros(300), np.sin(theta), np.cos(theta)], axis=1).astype(np.float32)
    assert dp.compute_caption_features(window)[35] == 0.0


def test_roll_wraparound_is_not_a_shift(dp):
    # Wrist upside down (z = -1 g): raw roll flips between +180 and -180 with
    # tiny x noise; unwrapped roll stays near 180 with tiny spread.
    rng = np.random.default_rng(0)
    window = from_gravity(0.0, 0.0, -1.0)
    window[:, 0] = rng.normal(0, 0.005, 300).astype(np.float32)
    features = dp.compute_caption_features(window)
    assert features[35] == 0.0
    assert features[21] < 2.0
    assert -180.0 <= features[20] < 180.0


def test_sine_dominant_frequency_and_peaks(dp):
    features = dp.compute_caption_features(movement_window(0.5 * np.sin(2 * np.pi * 2.0 * T)))
    assert features[32] == pytest.approx(2.0)
    assert features[33] > 0.95                               # mean removed: one bin holds the power
    assert features[30] == 20 and features[31] == 20         # 20 cycles in 10 s
    assert features[36] == 1.0 and features[34] == 0.0


def test_noise_below_prominence_has_no_peaks(dp):
    rng = np.random.default_rng(1)
    features = dp.compute_caption_features(movement_window(rng.normal(0, 0.01, 300)))
    assert features[30] == 0 and features[31] == 0
    assert features[36] == 0.0                               # noise is not rhythmic


def test_peak_min_distance(dp):
    # 8 Hz bumps (0.125 s apart) are closer than 0.2 s: not every bump counts.
    features = dp.compute_caption_features(movement_window(0.5 * np.sin(2 * np.pi * 8.0 * T)))
    # 80 bumps in 10 s, but at most one peak per 0.2 s can be kept
    assert features[30] <= 10 / cf.PEAK_MIN_DISTANCE_S
    assert features[30] < 80


def test_flat_window_has_no_dominant_rhythm(dp):
    features = dp.compute_caption_features(still_window())
    assert np.isnan(features[32]) and np.isnan(features[33])
    assert features[30] == 0 and features[31] == 0


def test_dc_offset_does_not_dominate(dp):
    # Large constant offset in movement (|a| = 1.5 g) plus a small 3 Hz ripple.
    features = dp.compute_caption_features(movement_window(0.5 + 0.1 * np.sin(2 * np.pi * 3.0 * T)))
    assert features[32] == pytest.approx(3.0)
    assert features[33] > 0.95


def test_dominant_frequency_band(dp):
    # 0.1 Hz drift is below the band; 4 Hz motion inside it dominates.
    m = 0.5 * np.sin(2 * np.pi * 0.1 * T) + 0.2 * np.sin(2 * np.pi * 4.0 * T)
    assert dp.compute_caption_features(movement_window(m))[32] == pytest.approx(4.0)


@pytest.mark.parametrize(
    "freq, amp, expected",
    [(2.0, 0.3, 1.0), (1.85, 0.3, 1.0), (2.0, 0.02, 0.0), (5.0, 0.3, 0.0), (0.4, 0.3, 0.0)],
)
def test_rhythmic_event(dp, freq, amp, expected):
    # in band, between bins, too small, too fast, too slow
    assert dp.compute_caption_features(movement_window(amp * np.sin(2 * np.pi * freq * T)))[36] == expected


@pytest.mark.parametrize("still_seconds, expected", [(6, 1.0), (5.5, 1.0), (4, 0.0), (0, 0.0)])
def test_still_period_length(dp, still_seconds, expected):
    n_still = int(still_seconds * FS)
    rng = np.random.default_rng(2)
    m = np.zeros(300)
    m[n_still:] = 0.3 * np.sin(2 * np.pi * 2.0 * T[n_still:]) + rng.normal(0, 0.05, 300 - n_still)
    assert dp.compute_caption_features(movement_window(m))[34] == expected


def test_still_ignores_calibration_offset(dp):
    # |a| = 1.03 g at rest (offset beyond a |movement| threshold) is still still.
    rng = np.random.default_rng(3)
    assert dp.compute_caption_features(movement_window(0.03 + rng.normal(0, 0.002, 300)))[34] == 1.0


# --- batch path ------------------------------------------------------------- #

def synthetic_batch() -> np.ndarray:
    rng = np.random.default_rng(4)
    windows = [still_window(), movement_window(0.5 * np.sin(2 * np.pi * 2.0 * T))]
    theta = np.radians(90) * T / 10
    windows.append(np.stack([np.zeros(300), np.sin(theta), np.cos(theta)], axis=1))
    windows.append(from_gravity(0.0, 0.0, -1.0) + rng.normal(0, 0.005, SHAPE))
    for _ in range(40):
        g = rng.normal(size=3)
        g /= np.linalg.norm(g)
        w = np.tile(g, (300, 1)) + rng.normal(0, rng.choice([0.002, 0.05, 0.3]), SHAPE)
        windows.append(w)
    return np.stack(windows).astype(np.float32)


def test_batch_equals_single(dp):
    batch = synthetic_batch()
    expected = np.stack([dp.compute_caption_features(w) for w in batch])
    got = dp.compute_caption_features_batch(batch)
    assert got.shape == (len(batch), 37) and got.dtype == np.float32
    np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(got[:, 30:32], expected[:, 30:32])
    np.testing.assert_array_equal(got[:, 34:], expected[:, 34:])


def test_batch_chunks_and_empty():
    batch = synthetic_batch()
    np.testing.assert_array_equal(
        cf.compute_features_batch(batch, chunk=7), cf.compute_features_batch(batch)
    )
    assert cf.compute_features_batch(np.zeros((0, 300, 3), np.float32)).shape == (0, 37)
    with pytest.raises(ValueError):
        cf.compute_features_batch(np.zeros((300, 3)))


# --- circular roll (features 20-23, 29) and quiet-window spectrum ----------- #

def roll_window(roll_deg: np.ndarray, pitch_deg: float | np.ndarray = 0.0) -> np.ndarray:
    """Gravity-only window with the given roll (and pitch) per sample, in degrees."""
    r = np.radians(np.broadcast_to(roll_deg, (300,)))
    p = np.radians(np.broadcast_to(pitch_deg, (300,)))
    return np.stack([-np.sin(r) * np.cos(p), np.sin(p), np.cos(r) * np.cos(p)], axis=1).astype(np.float32)


def test_roll_constant_matches_angle(dp):
    features = dp.compute_caption_features(roll_window(np.full(300, 30.0)))
    assert features[20] == pytest.approx(30.0, abs=0.05)
    assert features[21] < 0.05 and abs(features[22]) < 0.05 and abs(features[23]) < 0.05
    assert features[29] == pytest.approx(0.0, abs=1e-3)


def test_roll_is_circular_across_180(dp):
    # Palm up, roll alternating between about +178 and -178: one posture, not
    # 'very low' and 'very high' and not a 356-degree spread.
    rng = np.random.default_rng(5)
    features = dp.compute_caption_features(roll_window(180.0 + rng.normal(0, 1.0, 300)))
    assert cf.ROLL_MEAN_BRANCH_DEG <= features[20] < cf.ROLL_MEAN_BRANCH_DEG + 360
    assert features[20] == pytest.approx(180.0, abs=1.0)
    assert features[21] < 2.0
    assert features[22] > -5.0 and features[23] < 5.0
    assert features[35] == 0.0


def test_roll_mean_reported_in_branch_range():
    for angle in (-170.0, -150.0, 0.0, 150.0, 179.0):
        pitch, roll = cf.pitch_roll_deg(cf.gravity(roll_window(np.full(300, angle)).astype(np.float64)))
        mean = cf.roll_statistics(pitch, roll)["mean"]
        assert cf.ROLL_MEAN_BRANCH_DEG <= mean < cf.ROLL_MEAN_BRANCH_DEG + 360
        assert cf.wrap180(mean - angle) == pytest.approx(0.0, abs=0.05)


@pytest.mark.parametrize("start", [0.0, 160.0])
def test_roll_rotation_deviation_and_trend(dp, start):
    # 60-degree rotation about the forearm over 10 s, also across +-180.
    features = dp.compute_caption_features(roll_window(start + 6.0 * T))
    assert cf.wrap180(features[20] - (start + 30.0)) == pytest.approx(0.0, abs=1.0)
    assert features[22] == pytest.approx(-30.0, abs=3.0)      # min deviation from the mean
    assert features[23] == pytest.approx(30.0, abs=3.0)       # max deviation
    assert features[22] <= 0.0 <= features[23]
    assert features[29] == pytest.approx(6.0, rel=0.05)       # degrees per second
    assert features[35] == 1.0                                # 60-degree circular range


def test_roll_undefined_when_forearm_vertical(dp):
    # Forearm pointing down (pitch -80): roll is meaningless and swings wildly
    # with small x/z noise; all roll features are undefined (NaN), nothing else.
    rng = np.random.default_rng(6)
    window = roll_window(rng.uniform(-180, 180, 300), pitch_deg=-80.0)
    features = dp.compute_caption_features(window)
    assert np.isnan(cf.ROLL_UNDEFINED_VALUE)
    assert np.isnan(features[list(cf.ROLL_FEATURES)]).all()
    roll_free = np.delete(features, list(cf.ROLL_FEATURES) + list(cf.RHYTHM_FEATURES))
    assert np.isfinite(roll_free).all()
    batch = dp.compute_caption_features_batch(window[None])[0]
    np.testing.assert_array_equal(np.isnan(batch), np.isnan(features))
    assert features[35] == 0.0                                # no pitch change, roll ignored


def test_roll_uses_only_defined_samples(dp):
    # First half vertical (roll undefined), second half level with roll 40:
    # statistics come from the defined half only.
    pitch = np.where(np.arange(300) < 150, 85.0, 0.0)
    window = roll_window(np.where(np.arange(300) < 150, -120.0, 40.0), pitch_deg=pitch)
    pitch_deg, roll_deg = cf.pitch_roll_deg(cf.gravity(window.astype(np.float64)))
    defined = cf.roll_defined(pitch_deg)
    assert 0 < defined.sum() < 300
    features = dp.compute_caption_features(window)
    assert features[20] == pytest.approx(np.degrees(np.angle(np.exp(1j * np.radians(roll_deg[defined])).mean())), abs=0.01)


def test_roll_trend_pooled_within_runs():
    # Two defined runs separated by an undefined stretch, each rotating at
    # +3 degrees/s but offset by 100 degrees: the pooled slope is +3, not the
    # slope through the jump.
    t = np.arange(300) / FS
    roll = np.where(t < 5, 3.0 * t, 3.0 * t + 100.0)
    pitch = np.where((t >= 4.5) & (t < 5.5), 80.0, 0.0)
    trend = cf.roll_statistics(pitch, cf.wrap180(roll))["trend"]
    assert trend == pytest.approx(3.0, rel=1e-6)


def test_circular_range_handles_wrap():
    roll = cf.wrap180(np.linspace(170.0, 200.0, 300))         # 170 .. -160
    stats = cf.roll_statistics(np.zeros(300), roll)
    assert stats["range"] == pytest.approx(30.0, abs=1e-6)
    assert stats["std"] < 10.0


@pytest.mark.parametrize("std_g", [0.002, 0.008])
def test_quiet_window_has_no_dominant_frequency(dp, std_g):
    # Movement std below STILL_STD_G: frequency and share are undefined (NaN),
    # not the arg-max of noise and not a fake 0; nothing else is NaN.
    rng = np.random.default_rng(7)
    features = dp.compute_caption_features(movement_window(rng.normal(0, std_g, 300)))
    assert np.isnan(features[32]) and np.isnan(features[33])
    assert np.isnan(features).sum() == 2
    assert features[36] == 0.0                                # not rhythmic
    assert features[30] >= 0 and features[31] >= 0            # peak counts stay defined


def test_moving_window_keeps_dominant_frequency(dp):
    features = dp.compute_caption_features(movement_window(0.02 * np.sin(2 * np.pi * 1.0 * T)))
    assert features[32] == pytest.approx(1.0) and features[33] > 0.9


def test_batch_equals_single_for_roll_edge_cases(dp):
    rng = np.random.default_rng(8)
    windows = [
        roll_window(180.0 + rng.normal(0, 1.0, 300)),
        roll_window(160.0 + 6.0 * T),
        roll_window(rng.uniform(-180, 180, 300), pitch_deg=-80.0),
        roll_window(np.where(np.arange(300) < 150, -120.0, 40.0),
                    pitch_deg=np.where(np.arange(300) < 150, 85.0, 0.0)),
        roll_window(30.0 * np.sin(2 * np.pi * 0.2 * T), pitch_deg=55.0 + 10 * np.sin(2 * np.pi * 0.1 * T)),
    ]
    batch = np.stack(windows)
    expected = np.stack([dp.compute_caption_features(w) for w in batch])
    np.testing.assert_allclose(dp.compute_caption_features_batch(batch), expected, rtol=1e-4, atol=1e-3)


def test_only_documented_groups_can_be_nan(dp):
    rng = np.random.default_rng(9)
    windows = np.stack([
        roll_window(rng.uniform(-180, 180, 300), pitch_deg=-80.0),   # roll undefined
        movement_window(rng.normal(0, 0.002, 300)),                  # no rhythm
        movement_window(0.3 * np.sin(2 * np.pi * 1.5 * T)),          # defined
    ])
    feats = dp.compute_caption_features_batch(windows)
    nan_cols = set(np.flatnonzero(np.isnan(feats).any(axis=0)))
    allowed = set(cf.ROLL_FEATURES) | set(cf.RHYTHM_FEATURES)
    assert nan_cols <= allowed
    for cols in cf.UNDEFINED_FEATURE_GROUPS.values():
        group = np.isnan(feats[:, list(cols)])
        assert (group.all(axis=1) | ~group.any(axis=1)).all()         # all or none of a group
    assert np.isfinite(feats[2]).all()
    assert cf.FEATURE_PARAMS["version"] == 3
