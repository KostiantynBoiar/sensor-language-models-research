"""Training distortions: shapes, seeding, identities, shift rules, gravity kept."""

import numpy as np
import pytest

import augment as A
import caption_features as cf

NS = A.WINDOW_NS


def walking_like(seed=0, n=300):
    """Gravity on -x plus a 2 Hz movement on all axes."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 30.0
    w = np.zeros((n, 3))
    w[:, 0] = -1.0
    w += 0.3 * np.sin(2 * np.pi * 2.0 * t)[:, None] * np.array([1.0, 0.5, 0.2])
    return w + 0.005 * rng.normal(size=w.shape)


def people_windows(n=4, gaps=()):
    """n consecutive windows whose values encode (window index, sample index)."""
    X = np.zeros((n, A.N_SAMPLES, 3), np.float32)
    for k in range(n):
        X[k, :, 0] = k
        X[k, :, 1] = np.arange(A.N_SAMPLES)
    t = np.arange(n, dtype=np.int64) * NS
    for g in gaps:                                  # a gap before window g
        t[g:] += 5 * NS
    return X, t


def test_random_curves_shape_and_seed():
    a = A.random_curves(3, np.random.default_rng(1))
    b = A.random_curves(3, np.random.default_rng(1))
    assert a.shape == (A.N_SAMPLES, 3)
    assert np.array_equal(a, b)
    assert np.allclose(A.random_curves(2, np.random.default_rng(0), sigma=0.0), 1.0)


def test_zero_sigma_is_identity():
    w = walking_like()
    rng = np.random.default_rng(0)
    assert np.allclose(A.time_warp(w, rng, sigma=0.0), w)
    assert np.allclose(A.magnitude_warp(w, rng, sigma=0.0), w)
    assert np.allclose(A.magnitude_warp(w, rng, sigma=0.0, keep_gravity=False), w)


def test_time_warp_keeps_length_and_endpoints():
    w = walking_like()
    out = A.time_warp(w, np.random.default_rng(3))
    assert out.shape == w.shape
    assert np.allclose(out[0], w[0]) and np.allclose(out[-1], w[-1])
    assert not np.allclose(out, w)


def test_shared_time_warp_keeps_axes_in_step():
    # the same signal on every axis stays identical across axes with the shared curve
    w = np.repeat(walking_like()[:, :1], 3, axis=1)
    shared = A.time_warp(w, np.random.default_rng(5))
    per_axis = A.time_warp(w, np.random.default_rng(5), per_axis=True)
    assert np.allclose(shared[:, 0], shared[:, 1]) and np.allclose(shared[:, 0], shared[:, 2])
    assert not np.allclose(per_axis[:, 0], per_axis[:, 1])


def test_magnitude_warp_keeps_gravity_of_a_still_wrist():
    still = np.tile([0.0, -0.6, -0.8], (A.N_SAMPLES, 1))       # 1 g, not moving
    kept = A.magnitude_warp(still, np.random.default_rng(2))
    scaled = A.magnitude_warp(still, np.random.default_rng(2), keep_gravity=False)
    assert np.allclose(kept, still, atol=1e-9)
    assert np.abs(np.linalg.norm(scaled, axis=1) - 1).max() > 0.05   # the standard recipe fakes movement


def test_magnitude_warp_scales_movement_around_gravity():
    w = walking_like()
    out = A.magnitude_warp(w, np.random.default_rng(4))
    assert np.allclose(cf.gravity(out), cf.gravity(w), atol=0.05)
    assert not np.allclose(out, w)


def test_shift_borrows_only_from_adjacent_windows():
    X, t = people_windows(3)
    rng = np.random.default_rng(0)
    for _ in range(50):
        out, offset = A.shift(X, t, 1, rng)
        assert out.shape == (A.N_SAMPLES, 3)
        if offset > 0:                              # starts inside window 1, ends in window 2
            assert out[0, 0] == 1 and out[0, 1] == offset and out[-1, 0] == 2
        elif offset < 0:
            assert out[0, 0] == 0 and out[0, 1] == A.N_SAMPLES + offset and out[-1, 0] == 1
        else:
            assert np.array_equal(out, X[1])
        assert abs(offset) <= A.MAX_SHIFT


def test_shift_never_crosses_a_gap_or_the_edges():
    X, t = people_windows(3, gaps=(1, 2))           # no window is adjacent to another
    rng = np.random.default_rng(0)
    for i in range(3):
        for _ in range(30):
            out, offset = A.shift(X, t, i, rng)
            assert offset == 0 and np.array_equal(out, X[i])
    X1, t1 = people_windows(1)
    for _ in range(30):
        assert A.shift(X1, t1, 0, rng)[1] == 0


def test_distort_is_seeded_and_float32():
    X, t = people_windows(3)
    X = X + walking_like().astype(np.float32)[None]
    a = A.distort(X, t, 1, np.random.default_rng(9))
    b = A.distort(X, t, 1, np.random.default_rng(9))
    c = A.distort(X, t, 1, np.random.default_rng(10))
    assert a.dtype == np.float32 and a.shape == (A.N_SAMPLES, 3)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


@pytest.mark.parametrize("sigma", [0.2, 0.5])
def test_speed_curve_stays_positive_enough(sigma):
    out = A.time_warp(walking_like(), np.random.default_rng(0), sigma=sigma)
    assert np.isfinite(out).all()
