"""Percentile-based levels, statements, captions and statement indicators."""

import numpy as np
import pytest

import caption_features as cf
from data_processing import (
    ALL_STATEMENTS, EVENT_STATEMENTS, NUMERIC_TEMPLATES, UNDEFINED_OFFSET, UNDEFINED_STATEMENTS, DataProcessing,
)

LEVELS = DataProcessing.LEVELS


def constant_cuts(cuts: list[float]) -> np.ndarray:
    """(4, 34) percentiles with the same cut points for every feature."""
    return np.tile(np.asarray(cuts, dtype=np.float64)[:, None], (1, 34))


@pytest.fixture
def fitted(dp):
    dp.percentiles = constant_cuts([1.0, 2.0, 3.0, 4.0])
    return dp


# --- _value_to_level -------------------------------------------------------- #

@pytest.mark.parametrize(
    "value, level",
    [
        (-1e9, "very low"),   # below the training minimum
        (0.5, "very low"),
        (1.0, "very low"),    # at a cut point -> lower bin (right-closed bins)
        (1.001, "low"),
        (1.5, "low"),
        (2.0, "low"),
        (2.999, "medium"),
        (3.0, "medium"),
        (4.0, "high"),
        (4.001, "very high"),
        (1e9, "very high"),   # above the training maximum
    ],
)
def test_value_to_level_boundaries(fitted, value, level):
    assert fitted._value_to_level(value, 0) == level


def test_value_to_level_ties(dp):
    # Discrete feature: 20th and 40th percentiles coincide.
    dp.percentiles = constant_cuts([5.0, 5.0, 7.0, 9.0])
    assert dp._value_to_level(4.0, 0) == "very low"
    assert dp._value_to_level(5.0, 0) == "very low"   # at the tied cuts -> lowest bin
    assert dp._value_to_level(6.0, 0) == "medium"     # 'low' = (5, 5] is empty
    assert dp._value_to_level(9.0, 0) == "high"
    # All four cut points tied: only 'very low' and 'very high' are reachable.
    dp.percentiles = constant_cuts([0.0, 0.0, 0.0, 0.0])
    assert dp._value_to_level(-0.1, 0) == "very low"
    assert dp._value_to_level(0.0, 0) == "very low"
    assert dp._value_to_level(0.1, 0) == "very high"


def test_zero_inflated_peak_counts(dp):
    # The case this rule is for: most windows have 0 peaks, cuts (0, 0, 0, 2).
    dp.percentiles = constant_cuts([0.0, 0.0, 0.0, 2.0])
    assert dp._value_to_level(0.0, 30) == "very low"   # zero peaks are not 'high'
    assert dp._value_to_level(1.0, 30) == "high"
    assert dp._value_to_level(2.0, 30) == "high"
    assert dp._value_to_level(3.0, 30) == "very high"
    levels = dp.features_to_levels_batch(np.array([[v] * 34 + [0, 0, 0] for v in (0, 1, 2, 3)], float))
    assert levels[:, 30].tolist() == [0, 3, 3, 4]


def test_unreachable_levels_and_tie_report():
    from data_processing import percentile_tie_report, unreachable_levels

    assert unreachable_levels([0, 0, 0, 2]) == ["low", "medium"]
    assert unreachable_levels([1, 2, 3, 4]) == []
    assert unreachable_levels([0, 0, 0, 0]) == ["low", "medium", "high"]
    cuts = constant_cuts([1.0, 2.0, 3.0, 4.0])
    cuts[:, 30] = [0, 0, 0, 2]
    cuts[:, 5] = 0.0
    report = percentile_tie_report(cuts)
    assert sorted(report) == [5, 30]
    assert report[30]["unreachable"] == ["low", "medium"] and not report[30]["degenerate"]
    assert report[5]["degenerate"]
    assert report[30]["template"] == "The number of movement peaks is ...."


def test_value_to_level_uses_feature_column(dp):
    cuts = np.zeros((4, 34))
    cuts[:, 0] = [1, 2, 3, 4]
    cuts[:, 1] = [10, 20, 30, 40]
    dp.percentiles = cuts
    assert dp._value_to_level(5.0, 0) == "very high"
    assert dp._value_to_level(5.0, 1) == "very low"


def test_value_to_level_requires_percentiles(dp):
    with pytest.raises(RuntimeError, match="not fitted"):
        dp._value_to_level(0.0, 0)


def test_value_to_level_rejects_nan(fitted):
    with pytest.raises(ValueError):
        fitted._value_to_level(float("nan"), 0)


# --- vocabulary ------------------------------------------------------------- #

def test_all_statements_vocabulary():
    statements = DataProcessing.all_statements()
    assert len(NUMERIC_TEMPLATES) == 34 and len(EVENT_STATEMENTS) == 3
    assert len(statements) == 34 * 5 + 3 + 2 == 175
    assert len(set(statements)) == 175
    assert statements[0] == "The mean of the x-axis is very low."
    assert statements[4] == "The mean of the x-axis is very high."
    assert statements[170:173] == list(EVENT_STATEMENTS)
    assert statements[173:] == ["Wrist roll is undefined.", "There is no dominant rhythm."]
    assert UNDEFINED_OFFSET == 173


# --- statements / caption / indicators -------------------------------------- #

def test_statements_use_percentiles(fitted):
    features = np.zeros(37, dtype=np.float32)
    features[:34] = [0.0, 1.5, 2.5, 3.5, 9.0] * 6 + [0.0, 1.5, 2.5, 3.5]
    statements = fitted.features_to_statements(features)
    assert statements[:5] == [
        "The mean of the x-axis is very low.",
        "The variability of the x-axis is low.",
        "The minimum of the x-axis is medium.",
        "The maximum of the x-axis is high.",
        "The mean of the y-axis is very high.",
    ]
    assert statements[33] == "The power share of the dominant frequency is high."


def test_statements_follow_fitted_not_placeholder_binning(dp):
    # The old placeholder (round(val * 2 + 2)) would call 0.0 'medium'.
    dp.percentiles = constant_cuts([10.0, 20.0, 30.0, 40.0])
    statements = dp.features_to_statements(np.zeros(37, dtype=np.float32))
    assert all(s.endswith("is very low.") for s in statements)


def test_statements_after_fit(dp):
    rng = np.random.default_rng(0)
    train = rng.normal(size=(1000, 37))
    dp.fit_percentiles(train, ["P001"])
    median_window = np.median(train, axis=0)
    median_window[34:] = 0
    statements = dp.features_to_statements(median_window)
    assert all(s.endswith("is medium.") for s in statements)


def test_statements_require_percentiles(dp):
    with pytest.raises(RuntimeError):
        dp.features_to_statements(np.zeros(37))


def test_statements_reject_wrong_length(fitted):
    with pytest.raises(ValueError):
        fitted.features_to_statements(np.zeros(36))


@pytest.mark.parametrize("events, n_events", [((0, 0, 0), 0), ((1, 0, 0), 1), ((1, 1, 1), 3)])
def test_statement_count_and_events(fitted, events, n_events):
    features = np.zeros(37, dtype=np.float32)
    features[34:] = events
    statements = fitted.features_to_statements(features)
    assert len(statements) == 34 + n_events
    expected_events = [s for s, on in zip(EVENT_STATEMENTS, events) if on]
    assert statements[34:] == expected_events


def test_caption_joins_statements(fitted):
    features = np.zeros(37, dtype=np.float32)
    features[36] = 1
    caption = fitted.features_to_caption(features)
    assert caption == " ".join(fitted.features_to_statements(features))
    assert caption.endswith("There is sustained rhythmic movement.")


def test_indicators_consistent_with_statements(fitted):
    rng = np.random.default_rng(3)
    vocabulary = DataProcessing.all_statements()
    for _ in range(20):
        features = rng.uniform(0, 5, size=37).astype(np.float32)
        features[34:] = rng.integers(0, 2, size=3)
        indicators = fitted.features_to_indicators(features)
        statements = fitted.features_to_statements(features)
        assert indicators.shape == (175,)
        assert set(np.unique(indicators)) <= {0.0, 1.0}
        assert indicators.sum() == len(statements)
        assert [vocabulary[k] for k in np.flatnonzero(indicators)] == statements
        # exactly one level per numeric feature
        assert np.all(indicators[:170].reshape(34, 5).sum(axis=1) == 1)


# --- batch path ------------------------------------------------------------- #

def test_all_statements_is_cached_copy():
    assert DataProcessing.all_statements() == list(ALL_STATEMENTS)
    DataProcessing.all_statements().append("mutated")
    assert len(DataProcessing.all_statements()) == 175


def random_batch_at_cuts(dp, n: int, seed: int) -> np.ndarray:
    """Random windows where ~half the numeric values sit exactly on a cut point."""
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(n, 37))
    on_cut = rng.random((n, 34)) < 0.5
    which_cut = rng.integers(0, 4, size=(n, 34))
    cut_values = dp.percentiles[which_cut, np.arange(34)[None, :]]
    features[:, :34] = np.where(on_cut, cut_values, features[:, :34])
    features[:, 34:] = rng.integers(0, 2, size=(n, 3))
    return features


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_batch_matches_row_by_row(dp, dtype):
    rng = np.random.default_rng(7)
    train = rng.normal(size=(400, 37))
    train[:, 30] = np.round(train[:, 30] * 3)   # discrete feature with tied cut points
    dp.fit_percentiles(train, ["P001"])
    # cut points as float32 so values exactly at a cut survive the dtype cast
    dp.percentiles = dp.percentiles.astype(np.float32).astype(np.float64)
    features = random_batch_at_cuts(dp, 300, seed=8).astype(dtype)
    features[0, :34] = -1e9
    features[1, :34] = 1e9

    batch = dp.features_to_indicators_batch(features)
    assert batch.shape == (300, 175) and batch.dtype == np.uint8
    rows = np.stack([dp.features_to_indicators(row) for row in features])
    np.testing.assert_array_equal(batch, rows.astype(np.uint8))

    levels = dp.features_to_levels_batch(features)
    expected_levels = np.array(
        [[DataProcessing.LEVELS.index(dp._value_to_level(float(v), i)) for i, v in enumerate(row[:34])]
         for row in features]
    )
    np.testing.assert_array_equal(levels, expected_levels)


def test_batch_requires_percentiles(dp):
    with pytest.raises(RuntimeError):
        dp.features_to_indicators_batch(np.zeros((2, 37)))


def test_batch_rejects_bad_input(fitted):
    with pytest.raises(ValueError):
        fitted.features_to_indicators_batch(np.zeros(37))
    bad = np.zeros((2, 37))
    bad[1, 3] = np.nan
    with pytest.raises(ValueError):
        fitted.features_to_indicators_batch(bad)


def test_batch_empty(fitted):
    assert fitted.features_to_indicators_batch(np.zeros((0, 37))).shape == (0, 175)


# --- undefined features ------------------------------------------------------ #

ROLL = list(cf.ROLL_FEATURES)
RHYTHM = list(cf.RHYTHM_FEATURES)


def test_undefined_roll_gets_one_statement(fitted):
    features = np.full(37, 2.5, dtype=np.float32)
    features[34:] = 0
    features[ROLL] = np.nan
    statements = fitted.features_to_statements(features)
    assert len(statements) == 34 - 5 + 1
    assert not any("wrist roll is" in s and "undefined" not in s for s in statements)
    assert statements.count("Wrist roll is undefined.") == 1
    # in place of the roll block: after the pitch statements, before the trends
    k = statements.index("Wrist roll is undefined.")
    assert statements[k - 1] == "The maximum of wrist pitch is medium."
    assert statements[k + 1] == "The trend of the x-axis is medium."
    assert "There is no dominant rhythm." not in statements


def test_no_rhythm_gets_one_statement(fitted):
    features = np.full(37, 2.5, dtype=np.float32)
    features[34:] = (1, 0, 0)
    features[RHYTHM] = np.nan
    statements = fitted.features_to_statements(features)
    assert len(statements) == 34 - 2 + 1 + 1
    assert not any("dominant frequency" in s for s in statements)
    assert statements[-2:] == ["There is no dominant rhythm.", "There is a still period."]


def test_undefined_indicators_and_batch(fitted):
    rng = np.random.default_rng(11)
    features = rng.uniform(0, 5, size=(40, 37))
    features[:, 34:] = rng.integers(0, 2, size=(40, 3))
    features[::3][:, ROLL] = np.nan
    features[::4][:, RHYTHM] = np.nan
    batch = fitted.features_to_indicators_batch(features)
    vocabulary = DataProcessing.all_statements()
    for row, ind in zip(features, batch):
        np.testing.assert_array_equal(fitted.features_to_indicators(row), ind)
        statements = fitted.features_to_statements(row)
        assert sorted(vocabulary[k] for k in np.flatnonzero(ind)) == sorted(statements)
        assert ind[UNDEFINED_OFFSET] == np.isnan(row[20])
        assert ind[UNDEFINED_OFFSET + 1] == np.isnan(row[32])
        # an undefined feature has no level statement; a defined one exactly one
        per_feature = ind[:170].reshape(34, 5).sum(axis=1)
        np.testing.assert_array_equal(per_feature, ~np.isnan(row[:34]))
    levels = fitted.features_to_levels_batch(features)
    assert (levels[::3][:, [20, 21, 22, 23, 29]] == -1).all()
    assert (levels[np.isfinite(features[:, :34])] >= 0).all()


def test_partly_undefined_group_is_rejected(fitted):
    features = np.zeros((1, 37))
    features[0, 20] = np.nan                    # roll mean only
    with pytest.raises(ValueError, match="partly"):
        fitted.features_to_indicators_batch(features)
    with pytest.raises(ValueError, match="partly"):
        fitted.features_to_statements(features[0])


def test_undefined_statements_pass_label_word_check(synthetic_dictionary):
    from caption_leakage import build_forbidden_words, find_label_word_leaks

    forbidden = build_forbidden_words(synthetic_dictionary)
    assert find_label_word_leaks(list(UNDEFINED_STATEMENTS.values()), forbidden=forbidden) == []


def test_statement_count_range_is_29_to_37(fitted):
    fewest = np.full(37, 2.5, dtype=np.float32)
    fewest[34:] = 0
    fewest[ROLL + RHYTHM] = np.nan
    assert len(fitted.features_to_statements(fewest)) == 29
    most = np.full(37, 2.5, dtype=np.float32)
    most[34:] = 1
    assert len(fitted.features_to_statements(most)) == 37
