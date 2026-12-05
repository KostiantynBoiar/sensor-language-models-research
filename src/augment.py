"""Training distortions of 10-s, 30 Hz windows: shift, time warp, magnitude warp.

Proposal: every encoder arm sees the same distortions (time warp, magnitude
warp, a 2-s shift); the statements of a caption are recomputed on the
distorted window. Settings (agreed 2026-12-04, model_design.md section 3):

* time warp: smooth random speed curve, cubic spline through KNOTS + 2 points
  drawn from N(1, SIGMA^2) (SIGMA = 0.2, KNOTS = 4), as in ssl-wearables
  (sslearning/data/data_transformation.py, after Um et al. 2017). Difference:
  ONE curve shared by the three axes (ssl-wearables draws one per axis, which
  desynchronises x, y and z and bends the gravity direction in a way no wrist
  movement can). per_axis=True reproduces the ssl-wearables behaviour.
* magnitude warp: smooth random gain curve per axis, same spline and settings
  (Um et al. 2017; ssl-wearables has no magnitude warp), applied to the
  MOVEMENT part only: the window is split into gravity (the same zero-phase
  0.5 Hz low-pass as the caption features, caption_features.gravity) and
  movement (the rest), and only the movement is scaled. Scaling gravity too
  (the standard recipe) turns the ~1 g of a resting wrist into a wobbling
  0.8-1.2 g, i.e. fake slow movement: on 3,000 training windows it changed
  15.2 of the 37 caption slots per window, against 1.2 with gravity kept
  (decided by the researcher on 2026-12-05). keep_gravity=False gives the
  standard recipe.
* shift: the 300-sample crop moves by an integer in [-MAX_SHIFT, MAX_SHIFT]
  (60 samples = 2 s) into the neighbouring window, only if that window
  directly follows / precedes (start times exactly 10 s apart); otherwise the
  window is not shifted.

Order: shift -> time warp -> magnitude warp. All randomness comes from the
numpy Generator passed in, so a seed fixes every distortion.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

from caption_features import gravity

N_SAMPLES = 300
N_AXES = 3
SIGMA = 0.2
KNOTS = 4
MAX_SHIFT = 60
WINDOW_NS = 10 * 1_000_000_000

AUGMENT_PARAMS: dict = {
    "order": ["shift", "time_warp", "magnitude_warp"],
    "sigma": SIGMA,
    "knots": KNOTS,
    "max_shift_samples": MAX_SHIFT,
    "time_warp_curve": "shared by the three axes",
    "magnitude_warp_curve": "one per axis",
    "magnitude_warp_applies_to": "movement only (window minus caption_features.gravity); gravity kept",
    "shift_rule": "only into a window whose start is exactly 10 s later (earlier)",
}


def random_curves(n_curves: int, rng: np.random.Generator, sigma: float = SIGMA, knots: int = KNOTS,
                  length: int = N_SAMPLES) -> np.ndarray:
    """(length, n_curves) smooth curves around 1: cubic splines through knots + 2
    equally spaced points (both ends included) with values from N(1, sigma^2)."""
    xk = np.linspace(0.0, length - 1, knots + 2)
    yk = rng.normal(loc=1.0, scale=sigma, size=(knots + 2, n_curves))
    return CubicSpline(xk, yk, axis=0)(np.arange(length))


def time_warp(window: np.ndarray, rng: np.random.Generator, sigma: float = SIGMA, knots: int = KNOTS,
              per_axis: bool = False) -> np.ndarray:
    """Speeds the window up and slows it down smoothly, keeping its length.

    The speed curve is integrated to a warped time axis that runs from 0 to
    length - 1; the output at sample i is the input at the warped time i
    (linear interpolation), as in ssl-wearables' DA_TimeWarp.

    Args:
        window: (300, 3).
        per_axis: one curve per axis (ssl-wearables) instead of a shared one.
    """
    window = np.asarray(window, dtype=np.float64)
    length, n_axes = window.shape
    speed = random_curves(n_axes if per_axis else 1, rng, sigma, knots, length)
    if not np.all(speed > 0):                      # practically never at sigma 0.2
        speed = np.clip(speed, 1e-3, None)
    warped_t = np.cumsum(speed, axis=0)
    warped_t = (warped_t - warped_t[:1]) * ((length - 1) / (warped_t[-1:] - warped_t[:1]))
    grid = np.arange(length)
    out = np.empty_like(window)
    for a in range(n_axes):
        out[:, a] = np.interp(grid, warped_t[:, a if per_axis else 0], window[:, a])
    return out


def magnitude_warp(window: np.ndarray, rng: np.random.Generator, sigma: float = SIGMA,
                   knots: int = KNOTS, keep_gravity: bool = True) -> np.ndarray:
    """Multiplies each axis's movement by its own smooth random gain curve around 1.

    Args:
        window: (300, 3).
        keep_gravity: scale only window - gravity(window) and add the gravity
            back unchanged (used); False scales the whole signal (standard recipe).
    """
    window = np.asarray(window, dtype=np.float64)
    gain = random_curves(window.shape[1], rng, sigma, knots, window.shape[0])
    if not keep_gravity:
        return window * gain
    grav = gravity(window)
    return grav + (window - grav) * gain


def shift(X: np.ndarray, t: np.ndarray, i: int, rng: np.random.Generator,
          max_shift: int = MAX_SHIFT) -> tuple[np.ndarray, int]:
    """Window i moved by a random offset into a directly adjacent window.

    Args:
        X: (n, 300, 3) windows of ONE person (may be memory-mapped).
        t: (n,) window start times in ns.
        i: index of the window.

    Returns:
        ((300, 3) float64 window, offset actually applied in samples; 0 when the
        needed neighbour does not directly follow / precede).
    """
    offset = int(rng.integers(-max_shift, max_shift + 1)) if max_shift > 0 else 0
    if offset > 0 and i + 1 < len(t) and t[i + 1] - t[i] == WINDOW_NS:
        pair = np.concatenate([X[i], X[i + 1]], axis=0)
        return np.asarray(pair[offset: offset + N_SAMPLES], dtype=np.float64), offset
    if offset < 0 and i >= 1 and t[i] - t[i - 1] == WINDOW_NS:
        pair = np.concatenate([X[i - 1], X[i]], axis=0)
        start = N_SAMPLES + offset
        return np.asarray(pair[start: start + N_SAMPLES], dtype=np.float64), offset
    return np.asarray(X[i], dtype=np.float64), 0


def distort(X: np.ndarray, t: np.ndarray, i: int, rng: np.random.Generator,
            sigma: float = SIGMA, knots: int = KNOTS, max_shift: int = MAX_SHIFT,
            per_axis_time_warp: bool = False, keep_gravity: bool = True) -> np.ndarray:
    """shift -> time warp -> magnitude warp of window i; (300, 3) float32."""
    window, _ = shift(X, t, i, rng, max_shift)
    window = time_warp(window, rng, sigma, knots, per_axis=per_axis_time_warp)
    window = magnitude_warp(window, rng, sigma, knots, keep_gravity=keep_gravity)
    return window.astype(np.float32)
