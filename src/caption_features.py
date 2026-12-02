"""The 37 caption features of a 10-s, 30 Hz wrist window (proposal, Table tab:features).

Feature order (unchanged):
    0-23   mean, std, min, max of x, y, z, acceleration magnitude, pitch, roll
    24-29  trend (least-squares slope per second) of the same six channels
    30, 31 number of peaks / drops in acceleration magnitude
    32, 33 dominant frequency of acceleration magnitude (Hz) and its power share
    34-36  events: still period, large shift in wrist angle, sustained rhythmic movement

Channels: x, y, z in g; acceleration magnitude = |a| - 1 g on the raw (resampled)
signal; pitch and roll in degrees from the GRAVITY component (low-pass of
x, y, z).

Roll is an angle on a circle and is undefined when the forearm points up or
down, so its features (20-23 and trend 29) are circular statistics over the
samples where roll is defined (|pitch| <= ROLL_MAX_PITCH_DEG), see
roll_statistics():
    20  circular mean, reported in [ROLL_MEAN_BRANCH_DEG, ROLL_MEAN_BRANCH_DEG + 360)
    21  circular standard deviation sqrt(-2 ln R) in degrees (R: mean resultant length)
    22  minimum and 23 maximum of the deviation from the circular mean,
        wrapped to [-180, 180) (so 22 <= 0 <= 23; 23 - 22 is the spread)
    29  pooled least-squares slope of roll unwrapped within each run of
        consecutive defined samples (degrees per second)
A window without any defined roll sample gets NaN (ROLL_UNDEFINED_VALUE) for
all five: roll is undefined there, and a fill value such as 0 would read as a
real posture. Likewise, a window whose acceleration magnitude hardly varies
(std < SPECTRUM_MIN_STD_G) gets NaN for the dominant frequency (32) and its
power share (33): there is no rhythm whose frequency could be named. Captions
state both explicitly ("Wrist roll is undefined.", "There is no dominant
rhythm."; see data_processing.py) and the level cut points are fitted on the
defined values only. UNDEFINED_FEATURE_GROUPS lists these columns; no other
feature is ever NaN. The other channels keep linear statistics (mean, std, min, max). All detector thresholds below are fixed physical values (g,
degrees, Hz, s), chosen from physical reasoning and sanity-checked for
prevalence on training people only, without labels (proposal: "fixed
physical thresholds ... set on the training people's signal").

Two implementations: compute_features() for one window (readable reference)
and compute_features_batch() for (N, 300, 3) (vectorised except the peak
finder); tests check they agree.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

FS = 30
N_SAMPLES = 300
N_FEATURES = 37

GRAVITY_CUTOFF_HZ = 0.5
"""Low-pass cut-off for the gravity component. Wrist orientation changes
(posture, turning the hand) are slower than ~0.5 Hz, while the acceleration of
walking (~1-2.5 Hz steps) and of hand movements lies above it, so a 0.5 Hz
low-pass keeps gravity and rejects most body acceleration (a common choice
for wrist accelerometry, e.g. 0.3-0.5 Hz)."""

GRAVITY_ORDER = 4
"""Butterworth order of the gravity filter, applied forwards and backwards
(scipy.signal.sosfiltfilt) so it has zero phase: angle changes are not
delayed."""

GRAVITY_PADTYPE = "even"
GRAVITY_PADLEN = 90
"""Mirror ('even') padding of 3 s for sosfiltfilt at the window edges (3 s
covers the filter's settling time). Mirroring keeps the local mean at each
edge. Odd extension (scipy's default) reflects about the end VALUE, so when an
oscillation (e.g. arm swing) happens to end at a peak, the padding is offset
by twice that value and the gravity estimate swings by up to ~10 degrees at
the edge; mirroring only flattens a steady rotation slightly near the edges."""

ROLL_MAX_PITCH_DEG = 60.0
"""Roll (rotation about the forearm) is undefined when the forearm points
straight up or down (|pitch| near 90 degrees, gimbal lock), where tiny
movements swing it by up to 180 degrees. Roll features and the angle-shift
detector use only samples with |pitch| <= 60 degrees."""

ROLL_UNDEFINED_VALUE = float("nan")
"""Value of the five roll features (mean, std, min, max, trend) in a window
with no sample where roll is defined (forearm near vertical throughout): NaN,
i.e. undefined, not a fake 0-degree posture."""

NO_RHYTHM_VALUE = float("nan")
"""Value of the dominant frequency and its power share in a window without
rhythm (acceleration-magnitude std below SPECTRUM_MIN_STD_G)."""

ROLL_FEATURES: tuple[int, ...] = (20, 21, 22, 23, 29)
"""Columns of the roll features: circular mean, std, min and max deviation, trend."""

RHYTHM_FEATURES: tuple[int, ...] = (32, 33)
"""Columns that are meaningless without a rhythm: dominant frequency and its
power share. The other movement features stay defined in a quiet window: the
peak and drop counts are a true 0, the rhythmic-movement event is a true
'absent' (it needs std >= RHYTHM_MIN_STD_G > SPECTRUM_MIN_STD_G), and the
trends and statistics of acceleration magnitude are ordinary numbers."""

UNDEFINED_FEATURE_GROUPS: dict[str, tuple[int, ...]] = {
    "roll": ROLL_FEATURES,
    "no_rhythm": RHYTHM_FEATURES,
}
"""Feature columns that are NaN together when undefined; no other column is ever NaN."""

ROLL_MEAN_BRANCH_DEG = -156.0
"""Branch cut of the reported circular mean of roll: the mean is given in
[-156, 204) degrees. A circular mean must be cut somewhere to be ranked into
levels (otherwise the same posture just either side of +-180 would be 'very
low' or 'very high'); the cut is placed where window means are rarest. Rule
(label-free): circular mean roll of every 5th window of the 80 training people
(labelled and unlabelled; labels not read; 148,959 windows, of which 4.5% have
no defined roll), 1-degree bins, centre of the 30-degree arc holding the fewest
windows: -156 degrees (3.4% of windows in that arc; the density is lowest
between about +150 and -150, i.e. near palm-up)."""

ROLL_MIN_RESULTANT = 1e-12
"""Floor of the mean resultant length R in the circular std sqrt(-2 ln R),
so that perfectly opposed samples (R = 0) give a large finite std."""

PEAK_PROMINENCE_G = 0.1
"""Minimum prominence of a movement peak (and of a drop, on -movement), in g.
Sensor noise and quantisation are ~0.01 g; deliberate hand and arm motions and
the wrist impact of steps give excursions of 0.1-1 g. 0.1 g counts real
movement bursts but not noise ripples."""

PEAK_MIN_DISTANCE_S = 0.2
"""Minimum spacing of peaks (drops): 0.2 s, i.e. up to 5 per second, above the
fastest repetitive human limb movement (~4-5 Hz), so one burst is not counted
several times."""

FREQ_BAND_HZ = (0.3, 12.0)
"""Band searched for the dominant frequency. Below 0.3 Hz a 10-s window holds
fewer than 3 cycles (and posture drift dominates); above 12 Hz there is little
voluntary movement and the 30 Hz resampling filter rolls off towards the 15 Hz
Nyquist."""

STILL_STD_G = 0.01
"""A 1-s stretch is still if the std of acceleration magnitude within it is below
0.01 g: a few times the sensor noise, but below the ~0.02-0.1 g of typing,
fidgeting or gesturing. Using the std (not |movement|) makes the detector
insensitive to small calibration offsets of |a|."""

SPECTRUM_MIN_STD_G = STILL_STD_G
"""If acceleration magnitude over the whole window varies by less than STILL_STD_G
(0.01 g std, the stillness threshold), the window has no movement whose
frequency could be named: dominant frequency and power share are NaN
(NO_RHYTHM_VALUE, "There is no dominant rhythm.") instead of the arg-max of
the noise spectrum (in such windows the arg-max is spread
over the whole band, so half of all windows would otherwise get a random,
mostly 'high', dominant frequency)."""

STILL_SEGMENT_S = 1.0
"""Length of the stretches whose std is checked for stillness."""

STILL_MIN_S = 5.0
"""A still period lasts at least 5 s (half the window): every 1-s stretch inside
it is still."""

ANGLE_SHIFT_DEG = 45.0
"""A large shift in wrist angle: the range (max - min) of gravity pitch, or the
circular range of roll over its defined samples (the shortest arc holding
them all), within the window is at least 45 degrees, i.e. a clear
re-orientation of the wrist (turning the hand over, raising the forearm), not
the few-degree wobble of a resting arm."""

RHYTHM_BAND_HZ = (0.5, 3.0)
"""Rhythmic movement has its dominant frequency between 0.5 and 3 Hz: the range
of step and arm-swing cadence (walking ~1.6-2.2 Hz steps, arm swing at half
that), cycling cadence and repetitive manual motions."""

RHYTHM_MIN_SHARE = 0.3
"""Minimum share of the non-DC power of acceleration magnitude within +-1 frequency
bin (+-0.1 Hz) of the dominant frequency. With 0.1 Hz resolution a pure tone
whose frequency falls between bins spreads over neighbouring bins (spectral
leakage); summing the 3 bins makes the test independent of where the tone falls.
0.3 means one rhythm carries clearly more power than anything else."""

RHYTHM_MIN_STD_G = 0.05
"""Minimum std of acceleration magnitude (g) for rhythmic movement, so that a
periodic-looking ripple in a nearly still window is not called rhythmic."""


def undefined_mask(features: np.ndarray) -> dict[str, np.ndarray]:
    """{group: (N,) bool} windows whose UNDEFINED_FEATURE_GROUPS columns are NaN.

    Raises:
        ValueError: If a group is only partly NaN, or a column outside the
            groups is NaN (a bug, not an undefined value).
    """
    features = np.atleast_2d(np.asarray(features))
    nan = np.isnan(features)
    grouped = [c for cols in UNDEFINED_FEATURE_GROUPS.values() for c in cols]
    other = np.delete(nan, grouped, axis=1)
    if other.any():
        bad = sorted(set(np.flatnonzero(nan.any(axis=0))) - set(grouped))
        raise ValueError(f"NaN in feature columns {bad}, which are never undefined")
    out = {}
    for name, cols in UNDEFINED_FEATURE_GROUPS.items():
        group = nan[:, list(cols)]
        if (group.any(axis=1) & ~group.all(axis=1)).any():
            raise ValueError(f"feature group '{name}' {list(cols)} is only partly NaN")
        out[name] = group.all(axis=1)
    return out


def features_finite_or_undefined(features: np.ndarray) -> bool:
    """True iff features are finite except whole UNDEFINED_FEATURE_GROUPS set to NaN."""
    features = np.atleast_2d(np.asarray(features))
    if np.isinf(features).any():
        return False
    try:
        undefined_mask(features)
    except ValueError:
        return False
    return True


def _sos():
    return signal.butter(GRAVITY_ORDER, GRAVITY_CUTOFF_HZ, btype="low", fs=FS, output="sos")


_GRAVITY_SOS = _sos()
_TIME_S = np.arange(N_SAMPLES) / FS
_FREQS = np.fft.rfftfreq(N_SAMPLES, d=1 / FS)
_BAND = (_FREQS >= FREQ_BAND_HZ[0]) & (_FREQS <= FREQ_BAND_HZ[1])
_PEAK_DISTANCE = max(1, int(round(PEAK_MIN_DISTANCE_S * FS)))
_STILL_SEG = int(round(STILL_SEGMENT_S * FS))
# number of consecutive still 1-s segment starts that cover STILL_MIN_S
_STILL_RUN = int(round(STILL_MIN_S * FS)) - _STILL_SEG + 1


# --------------------------------------------------------------------------- #
# Shared channel helpers (axis=-1 is time)
# --------------------------------------------------------------------------- #

def gravity(xyz: np.ndarray) -> np.ndarray:
    """Zero-phase low-pass gravity component; xyz (..., T, 3) -> same shape."""
    return signal.sosfiltfilt(
        _GRAVITY_SOS, np.asarray(xyz, dtype=np.float64), axis=-2,
        padtype=GRAVITY_PADTYPE, padlen=min(GRAVITY_PADLEN, xyz.shape[-2] - 1),
    )


def pitch_roll_deg(grav: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pitch and roll (degrees) of gravity (..., T, 3).

    pitch = atan2(y, sqrt(x^2 + z^2)) in [-90, 90];
    roll = atan2(-x, z) in [-180, 180] (not unwrapped: it is circular and is
    only meaningful where |pitch| <= ROLL_MAX_PITCH_DEG, see roll_statistics()).
    """
    gx, gy, gz = grav[..., 0], grav[..., 1], grav[..., 2]
    pitch = np.degrees(np.arctan2(gy, np.sqrt(gx ** 2 + gz ** 2)))
    roll = np.degrees(np.arctan2(-gx, gz))
    return pitch, roll


def wrap180(angle: np.ndarray) -> np.ndarray:
    """Angle(s) in degrees wrapped to [-180, 180)."""
    return (np.asarray(angle, dtype=np.float64) + 180.0) % 360.0 - 180.0


def roll_defined(pitch: np.ndarray) -> np.ndarray:
    """Samples where roll is defined: |pitch| <= ROLL_MAX_PITCH_DEG."""
    return np.abs(pitch) <= ROLL_MAX_PITCH_DEG


def roll_statistics(pitch: np.ndarray, roll: np.ndarray) -> dict[str, np.ndarray]:
    """Circular roll statistics over the defined samples (see module docstring).

    Args:
        pitch, roll: (..., T) degrees (roll as from pitch_roll_deg()).

    Returns:
        {"mean", "std", "min", "max", "trend", "range"}, each (...,) float64.
        "range" is the circular range (shortest arc holding all defined samples),
        used by the angle-shift event. Windows with no defined sample get
        ROLL_UNDEFINED_VALUE (NaN) for the five features and range 0.
    """
    pitch = np.asarray(pitch, dtype=np.float64)
    roll = np.asarray(roll, dtype=np.float64)
    defined = roll_defined(pitch)
    n = defined.sum(axis=-1)
    has = n > 0
    rad = np.radians(roll)
    c = np.where(defined, np.cos(rad), 0.0).sum(axis=-1) / np.maximum(n, 1)
    s = np.where(defined, np.sin(rad), 0.0).sum(axis=-1) / np.maximum(n, 1)
    resultant = np.clip(np.hypot(c, s), ROLL_MIN_RESULTANT, 1.0)
    centre = np.degrees(np.arctan2(s, c))
    mean = ROLL_MEAN_BRANCH_DEG + np.mod(centre - ROLL_MEAN_BRANCH_DEG, 360.0)
    std = np.degrees(np.sqrt(-2.0 * np.log(resultant)))
    dev = wrap180(roll - centre[..., None])
    low = np.where(defined, dev, np.inf).min(axis=-1)
    high = np.where(defined, dev, -np.inf).max(axis=-1)

    # circular range = 360 - largest gap between neighbouring defined angles
    ordered = np.sort(np.where(defined, roll, np.nan), axis=-1)       # NaN last
    gaps = np.diff(ordered, axis=-1)
    inner = np.where(np.isnan(gaps), -np.inf, gaps).max(axis=-1, initial=-np.inf)
    last = np.take_along_axis(ordered, np.maximum(n - 1, 0)[..., None], axis=-1)[..., 0]
    wrap_gap = ordered[..., 0] + 360.0 - last
    circ_range = np.where(has, 360.0 - np.maximum(inner, wrap_gap), 0.0)

    trend = _roll_trend(roll, defined)
    fill = ROLL_UNDEFINED_VALUE
    return {
        "mean": np.where(has, mean, fill),
        "std": np.where(has, std, fill),
        "min": np.where(has, low, fill),
        "max": np.where(has, high, fill),
        "trend": np.where(has, trend, fill),
        "range": circ_range,
    }


def _roll_trend(roll: np.ndarray, defined: np.ndarray) -> np.ndarray:
    """Pooled within-run least-squares slope (degrees/s) of roll unwrapped
    within each run of consecutive defined samples; 0 without a run of >= 2."""
    t = _TIME_S[: roll.shape[-1]]
    pair = defined[..., 1:] & defined[..., :-1]
    step = np.where(pair, wrap180(np.diff(roll, axis=-1)), 0.0)
    zero = np.zeros(roll.shape[:-1] + (1,))
    unwrapped = np.concatenate([zero, np.cumsum(step, axis=-1)], axis=-1)  # up to a constant per run
    starts = defined & ~np.concatenate([np.zeros(pair.shape[:-1] + (1,), bool), pair], axis=-1)
    run = np.cumsum(starts, axis=-1)                                       # 1-based run id where defined

    flat_rows = int(np.prod(roll.shape[:-1], dtype=np.int64))
    width = roll.shape[-1] + 1
    ids = (np.arange(flat_rows).reshape(roll.shape[:-1])[..., None] * width + run)[defined]
    tt = np.broadcast_to(t, roll.shape)[defined]
    uu = unwrapped[defined]
    size = flat_rows * width
    cnt = np.bincount(ids, minlength=size)
    st = np.bincount(ids, tt, minlength=size)
    su = np.bincount(ids, uu, minlength=size)
    stu = np.bincount(ids, tt * uu, minlength=size)
    stt = np.bincount(ids, tt * tt, minlength=size)
    safe = np.maximum(cnt, 1)
    num = (stu - st * su / safe).reshape(flat_rows, width).sum(axis=1)
    den = (stt - st * st / safe).reshape(flat_rows, width).sum(axis=1)
    slope = np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), 0.0)
    return slope.reshape(roll.shape[:-1])


def slope_per_second(channels: np.ndarray) -> np.ndarray:
    """Least-squares slope (unit per second) along the last axis."""
    t = _TIME_S[: channels.shape[-1]]
    tc = t - t.mean()
    return (channels * tc).sum(axis=-1) / (tc ** 2).sum()


def _spectrum(movement: np.ndarray):
    """Dominant frequency, single-bin share and +-1-bin share (rhythm) of movement."""
    centred = movement - movement.mean(axis=-1, keepdims=True)
    power = np.abs(np.fft.rfft(centred, axis=-1)) ** 2
    nondc = power[..., 1:].sum(axis=-1)
    band_power = np.where(_BAND, power, -1.0)
    peak = np.argmax(band_power, axis=-1)
    peak_power = np.take_along_axis(power, peak[..., None], axis=-1)[..., 0]
    padded = np.concatenate([power, np.zeros(power.shape[:-1] + (1,))], axis=-1)
    lo = np.maximum(peak - 1, 1)                # never include the DC bin
    hi = peak + 1                               # may hit the zero pad
    neigh = (
        np.take_along_axis(padded, lo[..., None], axis=-1)[..., 0] * (lo < peak)
        + peak_power
        + np.take_along_axis(padded, hi[..., None], axis=-1)[..., 0]
    )
    flat = (movement.std(axis=-1) < SPECTRUM_MIN_STD_G) | (nondc <= 0)
    safe = np.where(nondc > 0, nondc, 1.0)
    freq = np.where(flat, NO_RHYTHM_VALUE, _FREQS[peak])
    share = np.where(flat, NO_RHYTHM_VALUE, np.minimum(peak_power / safe, 1.0))
    share3 = np.where(flat, 0.0, np.minimum(neigh / safe, 1.0))
    return freq, share, share3


def _longest_true_run(mask: np.ndarray) -> np.ndarray:
    """Length of the longest run of True along the last axis."""
    mask = np.asarray(mask, dtype=bool)
    csum = np.cumsum(mask, axis=-1)
    reset = np.maximum.accumulate(np.where(~mask, csum, 0), axis=-1)
    return (csum - reset).max(axis=-1, initial=0)


def _segment_std(movement: np.ndarray) -> np.ndarray:
    """Std of every length-STILL_SEGMENT_S stretch (sliding by one sample)."""
    seg = np.lib.stride_tricks.sliding_window_view(movement, _STILL_SEG, axis=-1)
    return seg.std(axis=-1)


def _angle_shift(pitch: np.ndarray, roll_range: np.ndarray) -> np.ndarray:
    """Range of pitch, or circular range of defined roll, >= ANGLE_SHIFT_DEG."""
    pitch_range = pitch.max(axis=-1) - pitch.min(axis=-1)
    return np.maximum(pitch_range, roll_range) >= ANGLE_SHIFT_DEG


def count_peaks(movement: np.ndarray) -> tuple[int, int]:
    """(peaks, drops) of one movement series: scipy find_peaks with
    PEAK_PROMINENCE_G and PEAK_MIN_DISTANCE_S on movement and -movement."""
    peaks, _ = signal.find_peaks(movement, prominence=PEAK_PROMINENCE_G, distance=_PEAK_DISTANCE)
    drops, _ = signal.find_peaks(-movement, prominence=PEAK_PROMINENCE_G, distance=_PEAK_DISTANCE)
    return len(peaks), len(drops)


# --------------------------------------------------------------------------- #
# Single window (reference implementation)
# --------------------------------------------------------------------------- #

def _roll_reference(pitch: np.ndarray, roll: np.ndarray) -> dict[str, float]:
    """Loop version of roll_statistics() for one window (readable reference)."""
    idx = np.flatnonzero(np.abs(pitch) <= ROLL_MAX_PITCH_DEG)
    if idx.size == 0:
        v = ROLL_UNDEFINED_VALUE
        return {"mean": v, "std": v, "min": v, "max": v, "trend": v, "range": 0.0}
    angles = roll[idx]
    vector = np.exp(1j * np.radians(angles)).mean()
    centre = np.degrees(np.angle(vector))
    resultant = min(max(abs(vector), ROLL_MIN_RESULTANT), 1.0)
    dev = wrap180(angles - centre)
    ordered = np.sort(angles)
    gaps = np.append(np.diff(ordered), ordered[0] + 360.0 - ordered[-1])
    num = den = 0.0
    t = _TIME_S[: len(roll)]
    for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
        if run.size < 2:
            continue
        u = np.unwrap(roll[run], period=360.0)
        tc = t[run] - t[run].mean()
        num += float((tc * (u - u.mean())).sum())
        den += float((tc ** 2).sum())
    return {
        "mean": ROLL_MEAN_BRANCH_DEG + float(np.mod(centre - ROLL_MEAN_BRANCH_DEG, 360.0)),
        "std": float(np.degrees(np.sqrt(-2.0 * np.log(resultant)))),
        "min": float(dev.min()),
        "max": float(dev.max()),
        "trend": num / den if den > 1e-12 else 0.0,
        "range": float(360.0 - gaps.max()),
    }


def compute_features(window: np.ndarray) -> np.ndarray:
    """37 caption features of one (300, 3) window at 30 Hz; float32."""
    window = np.asarray(window, dtype=np.float64)
    if window.ndim != 2 or window.shape[1] != 3:
        raise ValueError(f"Expected a (T, 3) window, got {window.shape}")
    x, y, z = window[:, 0], window[:, 1], window[:, 2]
    movement = np.sqrt(x ** 2 + y ** 2 + z ** 2) - 1.0
    pitch, roll = pitch_roll_deg(gravity(window))
    linear = [x, y, z, movement, pitch]
    roll_stats = _roll_reference(pitch, roll)

    features: list[float] = []
    for ch in linear:
        features += [ch.mean(), ch.std(), ch.min(), ch.max()]
    features += [roll_stats[k] for k in ("mean", "std", "min", "max")]
    t = _TIME_S[: len(x)]
    for ch in linear:
        features.append(np.polyfit(t, ch, 1)[0])
    features.append(roll_stats["trend"])
    features += list(count_peaks(movement))

    centred = movement - movement.mean()
    power = np.abs(np.fft.rfft(centred)) ** 2
    freqs = np.fft.rfftfreq(len(movement), d=1 / FS)
    band = np.flatnonzero((freqs >= FREQ_BAND_HZ[0]) & (freqs <= FREQ_BAND_HZ[1]))
    nondc = power[1:].sum()
    has_rhythm = not (movement.std() < SPECTRUM_MIN_STD_G or nondc <= 0)
    if has_rhythm:
        k = band[np.argmax(power[band])]
        dom_freq = freqs[k]
        share = min(power[k] / nondc, 1.0)
        share3 = power[max(k - 1, 1): k + 2].sum() / nondc
    else:
        dom_freq = share = NO_RHYTHM_VALUE
        share3 = 0.0
    features += [dom_freq, share]

    seg_std = _segment_std(movement)
    still = _longest_true_run(seg_std < STILL_STD_G) >= _STILL_RUN
    shift = bool(_angle_shift(pitch, np.float64(roll_stats["range"])))
    rhythmic = (
        has_rhythm
        and RHYTHM_BAND_HZ[0] <= dom_freq <= RHYTHM_BAND_HZ[1]
        and share3 >= RHYTHM_MIN_SHARE
        and movement.std() >= RHYTHM_MIN_STD_G
    )
    features += [float(still), float(shift), float(rhythmic)]
    return np.asarray(features, dtype=np.float32)


# --------------------------------------------------------------------------- #
# Batch
# --------------------------------------------------------------------------- #

def compute_features_batch(windows: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """37 caption features of (N, 300, 3) windows; (N, 37) float32.

    Equal (to float32 rounding) to stacking compute_features() over the windows.
    Processed in chunks to bound memory.
    """
    windows = np.asarray(windows)
    if windows.ndim != 3 or windows.shape[2] != 3:
        raise ValueError(f"Expected (N, T, 3) windows, got {windows.shape}")
    out = np.empty((windows.shape[0], N_FEATURES), dtype=np.float32)
    for start in range(0, windows.shape[0], chunk):
        out[start: start + chunk] = _batch(np.asarray(windows[start: start + chunk], dtype=np.float64))
    return out


def _batch(w: np.ndarray) -> np.ndarray:
    n = w.shape[0]
    feats = np.empty((n, N_FEATURES), dtype=np.float64)
    if n == 0:
        return feats
    movement = np.sqrt((w ** 2).sum(axis=2)) - 1.0
    pitch, roll = pitch_roll_deg(gravity(w))
    channels = np.stack([w[:, :, 0], w[:, :, 1], w[:, :, 2], movement, pitch], axis=1)  # (n, 5, T)
    roll_stats = roll_statistics(pitch, roll)

    stats = np.stack(
        [channels.mean(-1), channels.std(-1), channels.min(-1), channels.max(-1)], axis=-1
    )  # (n, 5, 4)
    feats[:, :20] = stats.reshape(n, 20)
    feats[:, 20:24] = np.stack([roll_stats[k] for k in ("mean", "std", "min", "max")], axis=-1)
    feats[:, 24:29] = slope_per_second(channels)
    feats[:, 29] = roll_stats["trend"]
    for i in range(n):
        feats[i, 30], feats[i, 31] = count_peaks(movement[i])
    freq, share, share3 = _spectrum(movement)
    feats[:, 32], feats[:, 33] = freq, share

    still = _longest_true_run(_segment_std(movement) < STILL_STD_G) >= _STILL_RUN
    shift = _angle_shift(pitch, roll_stats["range"])
    mstd = movement.std(axis=-1)
    rhythmic = (
        ~np.isnan(freq) & (freq >= RHYTHM_BAND_HZ[0]) & (freq <= RHYTHM_BAND_HZ[1])
        & (share3 >= RHYTHM_MIN_SHARE) & (mstd >= RHYTHM_MIN_STD_G)
    )
    feats[:, 34], feats[:, 35], feats[:, 36] = still, shift, rhythmic
    return feats.astype(np.float32)


FEATURE_PARAMS: dict = {
    "version": 3,
    "fs": FS,
    "gravity": {"filter": "butterworth sosfiltfilt", "order": GRAVITY_ORDER,
                "cutoff_hz": GRAVITY_CUTOFF_HZ, "padtype": GRAVITY_PADTYPE, "padlen": GRAVITY_PADLEN},
    "angles": ("degrees from gravity; roll features circular over samples with |pitch| <= "
               "roll_max_pitch_deg: circular mean (branch cut roll_mean_branch_deg), circular std "
               "sqrt(-2 ln R), min/max deviation from the circular mean wrapped to [-180, 180), "
               "pooled within-run slope of run-unwrapped roll"),
    "roll_max_pitch_deg": ROLL_MAX_PITCH_DEG,
    "roll_undefined_value": "nan",
    "no_rhythm_value": "nan",
    "undefined_feature_groups": {k: list(v) for k, v in UNDEFINED_FEATURE_GROUPS.items()},
    "roll_mean_branch_deg": ROLL_MEAN_BRANCH_DEG,
    "roll_min_resultant": ROLL_MIN_RESULTANT,
    "trend": "least-squares slope per second",
    "peak_prominence_g": PEAK_PROMINENCE_G,
    "peak_min_distance_s": PEAK_MIN_DISTANCE_S,
    "freq_band_hz": list(FREQ_BAND_HZ),
    "spectrum_min_std_g": SPECTRUM_MIN_STD_G,
    "still_std_g": STILL_STD_G,
    "still_segment_s": STILL_SEGMENT_S,
    "still_min_s": STILL_MIN_S,
    "angle_shift_deg": ANGLE_SHIFT_DEG,
    "rhythm_band_hz": list(RHYTHM_BAND_HZ),
    "rhythm_min_share": RHYTHM_MIN_SHARE,
    "rhythm_min_std_g": RHYTHM_MIN_STD_G,
}
