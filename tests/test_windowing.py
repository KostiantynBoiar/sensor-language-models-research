"""Benchmark windowing, window labels, label mapping and resampling."""

import numpy as np
import pandas as pd
import pytest

from conftest import REAL_DATA_DIR
from windowing import (
    ACTIVITY_CLASSES,
    SAMPLES_RAW,
    WINDOW_NS,
    annotation_class_lookup,
    make_windows,
    resample_windows,
    windows_from_dataframe,
)

SLEEP = "7030 sleeping;MET 0.95"
SIT = "occupation;office and administrative support;11580 office/computer work general;MET 1.5"
SIT2 = "leisure;miscellaneous;21016 sitting child care only active periods;MET 2.0"
WALK = "transportation;walking;17161 walking not as the single means of transports;MET 2.5"
T0 = np.int64(1_479_003_480_000_000_000)   # 2016-11-13 02:18:00
STEP = 10_000_000                          # 10 ms in ns


def recording(annotations: list, n_extra: int = 0, start: int = 0):
    """A 100 Hz recording whose sample k carries annotations[k]."""
    n = len(annotations) + n_extra
    time_ns = T0 + (start + np.arange(n)) * STEP
    xyz = np.zeros((n, 3))
    xyz[:, 2] = 1.0
    ann = list(annotations) + [None] * n_extra
    return time_ns, xyz, pd.Series(ann, dtype="object")


@pytest.fixture
def lookup(synthetic_dictionary):
    return annotation_class_lookup(synthetic_dictionary)


def cls(name: str) -> int:
    return ACTIVITY_CLASSES.index(name)


# --- label mapping ---------------------------------------------------------- #

def test_map_label_by_column_name(dp, synthetic_dictionary):
    # Reorder columns: .iloc[0] would now read a different scheme.
    assert dp.map_label(SIT) == "sitting"
    assert dp.map_label(SLEEP) == "sleep"
    reordered = synthetic_dictionary[["annotation", "label:Walmsley2020", "label:WillettsSpecific2018"]]
    lookup = annotation_class_lookup(reordered)
    assert lookup[SIT] == cls("sitting")


def test_map_label_nan_and_unknown(dp):
    assert dp.map_label(np.nan) is None
    assert dp.map_label(None) is None
    assert dp.map_label("not an annotation") is None


def test_map_label_duplicate_dictionary_rows(synthetic_dictionary, tmp_path, split_dir):
    from data_processing import DataProcessing

    dup = pd.concat([synthetic_dictionary, synthetic_dictionary.iloc[[0]]], ignore_index=True)
    data_dir = tmp_path / "dup"
    data_dir.mkdir()
    dup.to_csv(data_dir / "annotation-label-dictionary.csv", index=False)
    assert DataProcessing(data_dir, split_dir).map_label(SLEEP) == "sleep"


# --- windowing -------------------------------------------------------------- #

def test_windows_by_timestamp_and_full_only(lookup):
    # 2.5 windows of samples -> 2 full windows; the half window is dropped.
    t, xyz, ann = recording([SIT] * 2500)
    ws = make_windows(t, xyz, ann, lookup)
    assert len(ws) == 2
    np.testing.assert_array_equal(ws.t, [T0, T0 + WINDOW_NS])
    assert ws.X.shape == (2, 300, 3) and ws.X.dtype == np.float32
    assert ws.y.dtype == np.int8 and list(ws.y) == [cls("sitting")] * 2


def test_gap_drops_partial_bins(lookup):
    # Samples 0..1499, then a 2.3 s gap, then 2000 more samples.
    t1, xyz1, ann1 = recording([SIT] * 1500)
    t2, xyz2, ann2 = recording([WALK] * 2000, start=1500 + 230)
    t = np.concatenate([t1, t2])
    xyz = np.concatenate([xyz1, xyz2])
    ann = pd.concat([ann1, ann2], ignore_index=True)
    ws = make_windows(t, xyz, ann, lookup)
    # bin 0 full; bin 1 has 500 + 270 samples (gap inside); bin 2 full;
    # bin 3 partial (730). Bins stay anchored at the first sample.
    wid = (t - T0) // WINDOW_NS
    expected = [k for k in np.unique(wid) if (wid == k).sum() == SAMPLES_RAW]
    assert expected == [0, 2]
    np.testing.assert_array_equal((ws.t - T0) // WINDOW_NS, expected)


def test_nan_xyz_window_dropped(lookup):
    t, xyz, ann = recording([SIT] * 3000)
    xyz[1500, 0] = np.nan
    ws = make_windows(t, xyz, ann, lookup)
    np.testing.assert_array_equal(ws.t, [T0, T0 + 2 * WINDOW_NS])


def test_unsorted_input_is_sorted(lookup):
    t, xyz, ann = recording([SIT] * 1000 + [WALK] * 1000)
    order = np.random.default_rng(0).permutation(len(t))
    ws = make_windows(t[order], xyz[order], ann.iloc[order].reset_index(drop=True), lookup)
    assert list(ws.y) == [cls("sitting"), cls("walking")]


def test_unlabelled_windows_kept(lookup):
    t, xyz, ann = recording([None] * 1000 + [SLEEP] * 1000)
    ws = make_windows(t, xyz, ann, lookup)
    assert list(ws.y) == [-1, cls("sleep")]
    assert list(ws.y_annomode) == [-1, cls("sleep")]
    np.testing.assert_allclose(ws.purity, [1.0, 1.0])


def test_mostly_unannotated_window(lookup):
    # 300 walking samples, 700 unannotated: benchmark label = walking (NaN ignored),
    # NaN-counting mode = unlabelled; purity = 0.7 (the mode is 'unannotated').
    t, xyz, ann = recording([WALK] * 300 + [None] * 700)
    ws = make_windows(t, xyz, ann, lookup)
    assert ws.y[0] == cls("walking")
    assert ws.y_annomode[0] == -1
    assert ws.purity[0] == pytest.approx(0.7)


def test_mapped_mode_vs_raw_mode(lookup):
    # Raw mode is WALK (400) but two sitting codes together (600) win the mapped mode.
    t, xyz, ann = recording([WALK] * 400 + [SIT] * 300 + [SIT2] * 300)
    ws = make_windows(t, xyz, ann, lookup)
    assert ws.y[0] == cls("sitting")
    assert ws.y_annomode[0] == cls("walking")
    assert ws.purity[0] == pytest.approx(0.4)


def test_ties(lookup):
    # 500/500 annotated vs unannotated: the annotation wins.
    t, xyz, ann = recording([None] * 500 + [WALK] * 500)
    ws = make_windows(t, xyz, ann, lookup)
    assert ws.y[0] == cls("walking") and ws.y_annomode[0] == cls("walking")
    # 500/500 between classes: alphabetically first ('sleep' < 'walking').
    t, xyz, ann = recording([WALK] * 500 + [SLEEP] * 500)
    assert make_windows(t, xyz, ann, lookup).y[0] == cls("sleep")


def test_unknown_annotation_unlabelled(lookup):
    t, xyz, ann = recording(["something new"] * 1000)
    ws = make_windows(t, xyz, ann, lookup)
    assert ws.y[0] == -1 and ws.y_annomode[0] == -1 and ws.purity[0] == 1.0


def test_dataframe_path_parses_time(dp):
    n = 2000
    times = pd.date_range("2016-11-13 02:18:00", periods=n, freq="10ms")
    df = pd.DataFrame({
        "time": times.strftime("%Y-%m-%d %H:%M:%S.%f"),
        "x": 0.0, "y": 0.0, "z": 1.0,
        "annotation": pd.Categorical([SLEEP] * n),
    })
    ws = dp.extract_windows(df)
    assert len(ws) == 2 and ws.t[0] == T0


def test_empty_recording(lookup):
    ws = make_windows(np.zeros(0, np.int64), np.zeros((0, 3)), pd.Series([], dtype=object), lookup)
    assert len(ws) == 0 and ws.X.shape == (0, 300, 3)


# --- resampling ------------------------------------------------------------- #

def test_resample_shape_and_constant():
    xyz = np.tile([0.1, -0.2, 1.0], (1000, 1))
    out = resample_windows(xyz)
    assert out.shape == (300, 3) and out.dtype == np.float32
    # 'line' padding keeps a constant (gravity) signal constant up to the edges
    np.testing.assert_allclose(out, np.tile([0.1, -0.2, 1.0], (300, 1)), atol=1e-4)


def test_resample_batch_equals_single():
    rng = np.random.default_rng(0)
    batch = rng.normal(size=(4, 1000, 3))
    np.testing.assert_allclose(resample_windows(batch), np.stack([resample_windows(w) for w in batch]))


def test_resample_anti_aliasing():
    t = np.arange(1000) / 100
    low = np.sin(2 * np.pi * 2.0 * t)          # 2 Hz: kept
    high = np.sin(2 * np.pi * 40.0 * t)        # 40 Hz: above the 15 Hz Nyquist, removed
    xyz = np.stack([low, high, low + high], axis=1)
    out = resample_windows(xyz).astype(np.float64)
    inner = slice(30, 270)
    t30 = np.arange(300) / 30
    np.testing.assert_allclose(out[inner, 0], np.sin(2 * np.pi * 2.0 * t30)[inner], atol=0.02)
    assert np.abs(out[inner, 1]).max() < 0.02
    np.testing.assert_allclose(out[inner, 2], out[inner, 0], atol=0.03)


# --- real data -------------------------------------------------------------- #

@pytest.mark.data
def test_real_p001_windows(dp_real):
    ws = dp_real.extract_windows(dp_real.load("P001"))
    assert len(ws) > 5000
    assert np.all(np.diff(ws.t) >= WINDOW_NS)
    assert np.isin(ws.y, np.arange(-1, 10)).all()
    assert (ws.y >= 0).mean() > 0.5
    assert np.all((ws.purity > 0) & (ws.purity <= 1))


@pytest.fixture
def dp_real(real_dictionary, tmp_path):
    from data_processing import DataProcessing

    if not (REAL_DATA_DIR / "P001.csv.gz").exists():
        pytest.skip("P001.csv.gz not found")
    return DataProcessing(data_dir=REAL_DATA_DIR, split_dir=tmp_path)


# --- intensity label (Walmsley2020) ------------------------------------------ #

from windowing import INTENSITY_CLASSES, intensity_class_lookup  # noqa: E402

HOUSE = ("home activity;household chores;house cleaning;miscellaneous;"
         "5100 making bed/changing linens;MET 3.3")       # household-chores, light
VEHICLE = ("transportation;private transportation;16010 driving automobile or light truck "
           "(not a semi);MET 2.5")                         # vehicle, sedentary


def test_intensity_lookup_uses_walmsley_column(synthetic_dictionary):
    lookup = intensity_class_lookup(synthetic_dictionary)
    assert lookup[SLEEP] == INTENSITY_CLASSES.index("sleep")
    assert lookup[SIT] == INTENSITY_CLASSES.index("sedentary")
    assert lookup[VEHICLE] == INTENSITY_CLASSES.index("sedentary")
    assert lookup[HOUSE] == INTENSITY_CLASSES.index("light")
    assert lookup[WALK] == INTENSITY_CLASSES.index("moderate-vigorous")


def test_y_walmsley_window_label(lookup, synthetic_dictionary):
    ilookup = intensity_class_lookup(synthetic_dictionary)
    # window 0: sitting 600 + vehicle 400 -> y sitting, intensity sedentary;
    # window 1: walking 700 + house 300 -> y walking, intensity moderate-vigorous;
    # window 2: unannotated -> -1 for both
    t, xyz, ann = recording([SIT] * 600 + [VEHICLE] * 400 + [WALK] * 700 + [HOUSE] * 300, n_extra=1000)
    ws = make_windows(t, xyz, ann, lookup, ilookup)
    assert list(ws.y) == [cls("sitting"), cls("walking"), -1]
    sed, mv = INTENSITY_CLASSES.index("sedentary"), INTENSITY_CLASSES.index("moderate-vigorous")
    assert list(ws.y_walmsley) == [sed, mv, -1] and ws.y_walmsley.dtype == np.int8


def test_y_walmsley_mode_can_differ_from_class(lookup, synthetic_dictionary):
    # 450 house (light) + 300 walking + 250 walking-with-loads (both mod-vig):
    # class mode = walking (550), intensity mode = moderate-vigorous (550).
    walk_loads = ("home activity;miscellaneous;walking;5121 walking with moving and lifting loads "
                  "such as bikes and furniture;MET 4.0")
    t, xyz, ann = recording([HOUSE] * 450 + [WALK] * 300 + [walk_loads] * 250)
    ws = make_windows(t, xyz, ann, lookup, intensity_class_lookup(synthetic_dictionary))
    assert ws.y[0] == cls("walking")
    assert ws.y_walmsley[0] == INTENSITY_CLASSES.index("moderate-vigorous")


def test_y_walmsley_defaults_to_unlabelled_without_lookup(lookup):
    t, xyz, ann = recording([SLEEP] * 2000)
    ws = make_windows(t, xyz, ann, lookup)
    assert list(ws.y_walmsley) == [-1, -1]
