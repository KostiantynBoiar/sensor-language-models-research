"""Percentile-based levels, statements, captions and statement indicators."""

import numpy as np
import pytest

from data_processing import EVENT_STATEMENTS, NUMERIC_TEMPLATES, DataProcessing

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
        (1.0, "low"),         # at a cut point -> upper bin (left-closed bins)
        (1.5, "low"),
        (2.0, "medium"),
        (2.999, "medium"),
        (3.0, "high"),
        (4.0, "very high"),
        (1e9, "very high"),   # above the training maximum
    ],
)
def test_value_to_level_boundaries(fitted, value, level):
    assert fitted._value_to_level(value, 0) == level


def test_value_to_level_ties(dp):
    # Discrete feature: 20th and 40th percentiles coincide (e.g. a peak count).
    dp.percentiles = constant_cuts([5.0, 5.0, 7.0, 9.0])
    assert dp._value_to_level(4.0, 0) == "very low"
    assert dp._value_to_level(5.0, 0) == "medium"   # highest of the tied levels
    assert dp._value_to_level(6.0, 0) == "medium"
    # All four cut points tied: only 'very low' and 'very high' are reachable.
    dp.percentiles = constant_cuts([0.0, 0.0, 0.0, 0.0])
    assert dp._value_to_level(-0.1, 0) == "very low"
    assert dp._value_to_level(0.0, 0) == "very high"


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
    assert len(statements) == 34 * 5 + 3 == 173
    assert len(set(statements)) == 173
    assert statements[0] == "The mean of the x-axis is very low."
    assert statements[4] == "The mean of the x-axis is very high."
    assert statements[-3:] == list(EVENT_STATEMENTS)


# --- statements / caption / indicators -------------------------------------- #

def test_statements_use_percentiles(fitted):
    features = np.zeros(37, dtype=np.float32)
    features[:34] = [0.0, 1.0, 2.5, 3.0, 9.0] * 6 + [0.0, 1.0, 2.5, 3.0]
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
        assert indicators.shape == (173,)
        assert set(np.unique(indicators)) <= {0.0, 1.0}
        assert indicators.sum() == len(statements)
        assert [vocabulary[k] for k in np.flatnonzero(indicators)] == statements
        # exactly one level per numeric feature
        assert np.all(indicators[:170].reshape(34, 5).sum(axis=1) == 1)
