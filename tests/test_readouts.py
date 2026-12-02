"""Readouts: common API, determinism with the seed, class weighting."""

import numpy as np
import pytest

import readouts as R

SMALL = {
    "logreg": {"C": 1.0},
    "rff": {"bandwidth": 1.0, "C": 1.0, "dim": 64},
    "brf": {"n_estimators": 20, "min_samples_leaf": 1},
    "mlp": {"hidden": 16, "weight_decay": 1e-3, "epochs": 10, "batch": 64, "lr": 1e-2, "threads": 1},
}


def blobs(n=300, d=5, k=3, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, size=n)
    centres = rng.normal(scale=3.0, size=(k, d))
    X = centres[y] + rng.normal(size=(n, d))
    return X.astype(np.float32), y


@pytest.mark.parametrize("name", R.READOUT_NAMES)
def test_api_shapes_and_learning(name):
    X, y = blobs()
    model = R.make_readout(name, SMALL[name], seed=0, n_jobs=1).fit(X, y)
    proba = model.predict_proba(X[:50])
    assert proba.shape == (50, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    assert list(model.classes_) == [0, 1, 2]
    pred = model.predict(X)
    assert pred.shape == (300,) and set(pred) <= {0, 1, 2}
    assert (pred == y).mean() > 0.6          # separable blobs


@pytest.mark.parametrize("name", R.READOUT_NAMES)
def test_deterministic_given_seed(name):
    X, y = blobs()
    a = R.make_readout(name, SMALL[name], seed=3, n_jobs=1).fit(X, y).predict_proba(X)
    b = R.make_readout(name, SMALL[name], seed=3, n_jobs=1).fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("name", ["rff", "brf", "mlp"])
def test_seed_changes_random_parts(name):
    X, y = blobs()
    a = R.make_readout(name, SMALL[name], seed=0, n_jobs=1).fit(X, y).predict_proba(X)
    b = R.make_readout(name, SMALL[name], seed=1, n_jobs=1).fit(X, y).predict_proba(X)
    assert not np.array_equal(a, b)


def test_class_labels_with_gap():
    X, y = blobs(k=3)
    y = np.array([0, 4, 9])[y]                  # classes 0, 4, 9 only
    for name in R.READOUT_NAMES:
        model = R.make_readout(name, SMALL[name], seed=0, n_jobs=1).fit(X, y)
        assert list(model.classes_) == [0, 4, 9]
        assert set(model.predict(X)) <= {0, 4, 9}


def test_refuses_nan_and_unlabelled():
    X, y = blobs()
    bad = X.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        R.make_readout("logreg").fit(bad, y)
    with pytest.raises(ValueError, match="unlabelled"):
        R.make_readout("logreg").fit(X, np.where(np.arange(len(y)) == 0, -1, y))
    with pytest.raises(ValueError, match="Unknown readout"):
        R.make_readout("svm")


def test_class_balanced_weights():
    y = np.array([0] * 8 + [1] * 2)
    w = R.class_balanced_weights(y, 3)
    np.testing.assert_allclose(w, [10 / (2 * 8), 10 / (2 * 2), 0.0])
    # balanced weighting lifts the rare class in logistic regression
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.05).astype(int)
    X = (y[:, None] * 0.7 + rng.normal(size=(2000, 2))).astype(np.float32)
    pred = R.make_readout("logreg", {"C": 1.0}).fit(X, y).predict(X)
    assert pred.mean() > 0.2                    # unweighted LR would almost never predict class 1


def test_brf_uses_benchmark_settings():
    X, y = blobs()
    model = R.make_readout("brf", {"n_estimators": 5}, seed=7, n_jobs=1).fit(X, y)
    params = model.model_.get_params()
    assert params["replacement"] is True and params["bootstrap"] is True
    assert params["sampling_strategy"] == "not minority" and params["max_features"] == "sqrt"
    assert params["random_state"] == 7 and params["n_estimators"] == 5
    assert R.BRF_BENCHMARK_PARAMS["n_estimators"] == 3000


def test_rff_dimension_and_standardiser_from_training_only():
    X, y = blobs(d=4)
    model = R.make_readout("rff", {"bandwidth": 1.0, "C": 1.0}, seed=0).fit(X, y)
    assert model.W_.shape == (4, R.RFF_DIM)
    assert model._features(X[:3]).shape == (3, R.RFF_DIM)
    np.testing.assert_allclose(model.scaler_.mean_, X.astype(np.float64).mean(axis=0), rtol=1e-6)


@pytest.mark.parametrize("chunk", [8 * 300 * 2, 8 * 7 * 3, 1, 256 * 2**20])
def test_standardiser_blocks_are_bit_identical_to_whole_array(monkeypatch, chunk):
    # small blocks force many column / row chunks; the result must not change
    rng = np.random.default_rng(1)
    X = (rng.normal(size=(300, 7)) * rng.uniform(0.01, 100, size=7) + 5).astype(np.float32)
    X[:, 3] = 2.0                                     # constant column -> scale 1
    monkeypatch.setattr(R, "STANDARDISER_CHUNK_BYTES", chunk)
    s = R.Standardiser().fit(X)
    X64 = X.astype(np.float64)
    np.testing.assert_array_equal(s.mean_, X64.mean(axis=0))
    std = X64.std(axis=0)
    np.testing.assert_array_equal(s.scale_, np.where(std > 0, std, 1.0))
    np.testing.assert_array_equal(s.transform(X), ((X64 - s.mean_) / s.scale_).astype(np.float32))
    assert s.transform(X, dtype=np.float64).dtype == np.float64


@pytest.mark.parametrize("name", R.READOUT_NAMES)
def test_predict_proba_full_scatters_to_fixed_classes(name):
    X, y = blobs(k=3)
    y = np.array([0, 4, 9])[y]
    model = R.make_readout(name, SMALL[name], seed=0, n_jobs=1).fit(X, y)
    full = model.predict_proba_full(X[:40], 10)
    assert full.shape == (40, 10) and full.dtype == np.float32
    np.testing.assert_array_equal(full[:, [0, 4, 9]], model.predict_proba(X[:40]).astype(np.float32))
    assert not full[:, [1, 2, 3, 5, 6, 7, 8]].any()
    with pytest.raises(ValueError):
        model.predict_proba_full(X[:5], 9)


def test_non_finite_probabilities_are_refused(monkeypatch):
    X, y = blobs()
    model = R.make_readout("logreg", SMALL["logreg"], seed=0, n_jobs=1).fit(X, y)
    bad = model.predict_proba(X[:4])
    bad[1, 0] = np.nan
    monkeypatch.setattr(model, "predict_proba", lambda X: bad)
    with pytest.raises(FloatingPointError):
        model.predict_proba_full(X[:4], 10)
    with pytest.raises(FloatingPointError):
        model.predict(X[:4])


def test_mlp_leaves_global_torch_rng_alone():
    torch = pytest.importorskip("torch")
    X, y = blobs()
    torch.manual_seed(1234)
    expected = torch.rand(3)
    torch.manual_seed(1234)
    a = R.make_readout("mlp", SMALL["mlp"], seed=5, n_jobs=1).fit(X, y).predict_proba(X)
    assert torch.equal(torch.rand(3), expected)
    torch.manual_seed(999)                       # other global state, same result
    b = R.make_readout("mlp", SMALL["mlp"], seed=5, n_jobs=1).fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(a, b)
