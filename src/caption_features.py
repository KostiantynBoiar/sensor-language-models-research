"""The 37 caption features of a 10-s, 30 Hz wrist window (proposal, Table tab:features).

Feature order (unchanged):
    0-23   mean, std, min, max of x, y, z, overall movement, pitch, roll
    24-29  trend (least-squares slope per second) of the same six channels
    30, 31 number of peaks / drops in overall movement
    32, 33 dominant frequency of overall movement (Hz) and its power share
    34-36  events: still period, large shift in wrist angle, sustained rhythmic movement

Channels: x, y, z in g; overall movement = |a| - 1 g on the raw (resampled)
signal; pitch and roll in degrees from the GRAVITY component (low-pass of
x, y, z). All detector thresholds below are fixed physical values (g,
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
movements swing it by up to 180 degrees. The angle-shift detector ignores roll
at samples with |pitch| above 60 degrees."""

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

SPECTRUM_MIN_STD_G = 1e-3
"""If overall movement varies by less than 1 mg (std, below the ~4 mg
resolution of the recording device) the window is treated as flat: dominant
frequency 0 Hz and power share 0 instead of the arg-max of pure noise."""

STILL_STD_G = 0.01
"""A 1-s stretch is still if the std of overall movement within it is below
0.01 g: a few times the sensor noise, but below the ~0.02-0.1 g of typing,
fidgeting or gesturing. Using the std (not |movement|) makes the detector
insensitive to small calibration offsets of |a|."""

STILL_SEGMENT_S = 1.0
"""Length of the stretches whose std is checked for stillness."""

STILL_MIN_S = 5.0
"""A still period lasts at least 5 s (half the window): every 1-s stretch inside
it is still."""

ANGLE_SHIFT_DEG = 45.0
"""A large shift in wrist angle: the range (max - min) of gravity pitch, or of
roll where defined, within the window is at least 45 degrees, i.e. a clear
re-orientation of the wrist (turning the hand over, raising the forearm), not
the few-degree wobble of a resting arm."""

RHYTHM_BAND_HZ = (0.5, 3.0)
"""Rhythmic movement has its dominant frequency between 0.5 and 3 Hz: the range
of step and arm-swing cadence (walking ~1.6-2.2 Hz steps, arm swing at half
that), cycling cadence and repetitive manual motions."""

RHYTHM_MIN_SHARE = 0.3
"""Minimum share of the non-DC power of overall movement within +-1 frequency
bin (+-0.1 Hz) of the dominant frequency. With 0.1 Hz resolution a pure tone
whose frequency falls between bins spreads over neighbouring bins (spectral
leakage); summing the 3 bins makes the test independent of where the tone falls.
0.3 means one rhythm carries clearly more power than anything else."""

RHYTHM_MIN_STD_G = 0.05
"""Minimum std of overall movement (g) for rhythmic movement, so that a
periodic-looking ripple in a nearly still window is not called rhythmic."""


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
    roll = atan2(-x, z), unwrapped along time (no +-180 jumps) and shifted by a
    multiple of 360 so that its window mean lies in [-180, 180).
    """
    gx, gy, gz = grav[..., 0], grav[..., 1], grav[..., 2]
    pitch = np.degrees(np.arctan2(gy, np.sqrt(gx ** 2 + gz ** 2)))
    roll = np.unwrap(np.degrees(np.arctan2(-gx, gz)), period=360.0, axis=-1)
    roll = roll - 360.0 * np.round(roll.mean(axis=-1, keepdims=True) / 360.0)
    return pitch, roll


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
    flat = movement.std(axis=-1) < SPECTRUM_MIN_STD_G
    safe = np.where(nondc > 0, nondc, 1.0)
    freq = np.where(flat, 0.0, _FREQS[peak])
    share = np.where(flat, 0.0, peak_power / safe)
    share3 = np.where(flat, 0.0, np.minimum(neigh / safe, 1.0))
    return freq, np.minimum(share, 1.0), share3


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


def _angle_shift(pitch: np.ndarray, roll: np.ndarray) -> np.ndarray:
    pitch_range = pitch.max(axis=-1) - pitch.min(axis=-1)
    defined = np.abs(pitch) <= ROLL_MAX_PITCH_DEG
    roll_hi = np.where(defined, roll, -np.inf).max(axis=-1)
    roll_lo = np.where(defined, roll, np.inf).min(axis=-1)
    roll_range = np.where(defined.any(axis=-1), roll_hi - roll_lo, 0.0)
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

def compute_features(window: np.ndarray) -> np.ndarray:
    """37 caption features of one (300, 3) window at 30 Hz; float32."""
    window = np.asarray(window, dtype=np.float64)
    if window.ndim != 2 or window.shape[1] != 3:
        raise ValueError(f"Expected a (T, 3) window, got {window.shape}")
    x, y, z = window[:, 0], window[:, 1], window[:, 2]
    movement = np.sqrt(x ** 2 + y ** 2 + z ** 2) - 1.0
    pitch, roll = pitch_roll_deg(gravity(window))
    channels = [x, y, z, movement, pitch, roll]

    features: list[float] = []
    for ch in channels:
        features += [ch.mean(), ch.std(), ch.min(), ch.max()]
    t = _TIME_S[: len(x)]
    for ch in channels:
        features.append(np.polyfit(t, ch, 1)[0])
    features += list(count_peaks(movement))

    centred = movement - movement.mean()
    power = np.abs(np.fft.rfft(centred)) ** 2
    freqs = np.fft.rfftfreq(len(movement), d=1 / FS)
    band = np.flatnonzero((freqs >= FREQ_BAND_HZ[0]) & (freqs <= FREQ_BAND_HZ[1]))
    nondc = power[1:].sum()
    if movement.std() < SPECTRUM_MIN_STD_G or nondc <= 0:
        dom_freq = share = share3 = 0.0
    else:
        k = band[np.argmax(power[band])]
        dom_freq = freqs[k]
        share = power[k] / nondc
        share3 = power[max(k - 1, 1): k + 2].sum() / nondc
    features += [dom_freq, min(share, 1.0)]

    seg_std = _segment_std(movement)
    still = _longest_true_run(seg_std < STILL_STD_G) >= _STILL_RUN
    shift = bool(_angle_shift(pitch, roll))
    rhythmic = (
        RHYTHM_BAND_HZ[0] <= dom_freq <= RHYTHM_BAND_HZ[1]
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
    channels = np.stack([w[:, :, 0], w[:, :, 1], w[:, :, 2], movement, pitch, roll], axis=1)  # (n, 6, T)

    stats = np.stack(
        [channels.mean(-1), channels.std(-1), channels.min(-1), channels.max(-1)], axis=-1
    )  # (n, 6, 4)
    feats[:, :24] = stats.reshape(n, 24)
    feats[:, 24:30] = slope_per_second(channels)
    for i in range(n):
        feats[i, 30], feats[i, 31] = count_peaks(movement[i])
    freq, share, share3 = _spectrum(movement)
    feats[:, 32], feats[:, 33] = freq, share

    still = _longest_true_run(_segment_std(movement) < STILL_STD_G) >= _STILL_RUN
    shift = _angle_shift(pitch, roll)
    mstd = movement.std(axis=-1)
    rhythmic = (
        (freq >= RHYTHM_BAND_HZ[0]) & (freq <= RHYTHM_BAND_HZ[1])
        & (share3 >= RHYTHM_MIN_SHARE) & (mstd >= RHYTHM_MIN_STD_G)
    )
    feats[:, 34], feats[:, 35], feats[:, 36] = still, shift, rhythmic
    return feats.astype(np.float32)


FEATURE_PARAMS: dict = {
    "version": 1,
    "fs": FS,
    "gravity": {"filter": "butterworth sosfiltfilt", "order": GRAVITY_ORDER,
                "cutoff_hz": GRAVITY_CUTOFF_HZ, "padtype": GRAVITY_PADTYPE, "padlen": GRAVITY_PADLEN},
    "angles": "degrees from gravity; roll unwrapped, window mean in [-180, 180)",
    "roll_max_pitch_deg": ROLL_MAX_PITCH_DEG,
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
