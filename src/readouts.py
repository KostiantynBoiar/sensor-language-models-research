"""The four classification readouts of the proposal (Table tab:readouts).

One API for all four, on plain arrays, so that the rule baseline uses them now
and the frozen-encoder linear probes reuse them later::

    model = make_readout("logreg", {"C": 1e-2}, seed=0)
    model.fit(X_train, y_train)            # y: int class indices
    proba = model.predict_proba(X_val)     # (n, len(model.classes_))
    full = model.predict_proba_full(X_val, 10)   # (n, 10) over the fixed class list
    pred = model.predict(X_val)            # values of model.classes_

Readouts
--------
* ``logreg``  logistic regression, the linear probe: standardised inputs,
  multinomial (softmax) loss, L2 penalty, lbfgs. Parameter: ``C``.
* ``rff``     logistic regression on RFF_DIM = 1,024 random Fourier features
  (Rahimi & Recht 2007) of the standardised inputs, approximating a Gaussian
  kernel exp(-||a - b||^2 / (2 l^2)): z(x) = sqrt(2/D) cos(x W / l + b) with
  W ~ N(0, 1) and b ~ U(0, 2 pi) drawn once from the seed and never trained.
  The length-scale is l = ``bandwidth`` * sqrt(d) (d = number of inputs), so a
  bandwidth of 1 is about the typical distance between standardised points.
  Parameters: ``bandwidth``, ``C``.
* ``brf``     imbalanced-learn BalancedRandomForestClassifier with the
  benchmark forest settings (third_party/capture24/rf.py DEFAULT_ATTRIBUTES as
  used in src/scripts/benchmark_reproduction.py): n_estimators=3000,
  replacement=True, sampling_strategy='not minority', bootstrap=True,
  max_features='sqrt' unless tuned. No oob score (it does not change the fit).
  Parameters: any BalancedRandomForestClassifier argument, e.g.
  ``min_samples_leaf``, ``max_features``.
* ``mlp``     small neural network (torch): standardised inputs -> one trained
  hidden layer (ReLU) -> 10 class scores. AdamW (lr MLP_LR), batch MLP_BATCH,
  MLP_EPOCHS full passes, no early stopping (validation people only choose
  among the pre-declared trials). Deterministic given the seed (initial
  weights and batch order come from a torch.Generator seeded with it; torch
  deterministic algorithms; fixed thread count). Parameters: ``hidden``,
  ``weight_decay``.

Class imbalance (fixed choice, not tuned)
-----------------------------------------
Every arm is scored by macro-F1, where a rare class counts as much as sleep.
LR, RFF and MLP therefore use class-balanced weights: class k gets weight
n / (K * n_k) in the loss (sklearn's class_weight='balanced'; the same formula
in the MLP's cross-entropy). The balanced random forest balances itself by
undersampling each tree's sample ('not minority') and gets no extra weights.

Seeds
-----
``seed`` fixes every random part: the RFF weights, the forest's resampling and
feature draws, the MLP's initial weights and batch order. Logistic regression
with lbfgs has no random part, so its five seeds give identical results.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np

READOUT_NAMES: tuple[str, ...] = ("logreg", "rff", "brf", "mlp")

CLASS_WEIGHT = "balanced"
"""Class weighting of LR, RFF and MLP (see module docstring)."""

LOGREG_MAX_ITER = 1000
LOGREG_TOL = 1e-4

RFF_DIM = 1024
"""Number of random Fourier features (as many as an encoder gives its probe)."""

BRF_BENCHMARK_PARAMS: dict = {
    "n_estimators": 3000,
    "replacement": True,
    "sampling_strategy": "not minority",
    "bootstrap": True,
    "max_features": "sqrt",
}
"""Benchmark forest settings (rf.py DEFAULT_ATTRIBUTES without oob_score,
n_jobs and random_state, plus imbalanced-learn's old bootstrap default)."""

MLP_EPOCHS = 20
MLP_BATCH = 1024
MLP_LR = 1e-3
MLP_THREADS = 8
"""Torch CPU threads used by the MLP; fixed so that results do not depend on
the machine's core count."""


def class_balanced_weights(y: np.ndarray, n_classes: int) -> np.ndarray:
    """n / (K * n_k) per class index 0..n_classes-1 (0 for absent classes);
    K is the number of classes present, as in sklearn's 'balanced'."""
    counts = np.bincount(np.asarray(y, dtype=np.int64), minlength=n_classes).astype(np.float64)
    present = counts > 0
    weights = np.zeros(n_classes)
    weights[present] = counts.sum() / (present.sum() * counts[present])
    return weights


STANDARDISER_CHUNK_BYTES = 256 * 2**20
"""Size of the float64 blocks the Standardiser works on, so that a large probe
input (e.g. 500k x 1,024 float32) is never copied to float64 as a whole."""


@dataclass
class Standardiser:
    """Column mean / std from the training inputs only (std 0 -> 1).

    Computed in float64 on blocks of columns (fit) or rows (transform), never
    on a float64 copy of the whole input. Column blocks (at least 2 wide)
    reduce over the rows in the same order as the whole array, so the result
    is bit-identical to X.astype(float64).mean(axis=0) / .std(axis=0).
    """

    mean_: np.ndarray | None = None
    scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "Standardiser":
        X = np.asarray(X)
        n, d = X.shape
        # blocks of >= 2 columns: numpy reduces a single column pairwise but
        # several columns row by row, as on the whole array
        step = max(2, STANDARDISER_CHUNK_BYTES // (8 * max(n, 1)))
        bounds = list(range(0, d, step)) + [d]
        if len(bounds) > 2 and bounds[-1] - bounds[-2] == 1:
            del bounds[-2]                            # no trailing one-column block
        mean, std = np.empty(d), np.empty(d)
        for start, stop in zip(bounds[:-1], bounds[1:]):
            block = np.asarray(X[:, start:stop], dtype=np.float64)
            mean[start:stop] = block.mean(axis=0)
            std[start:stop] = block.std(axis=0)
        self.mean_ = mean
        self.scale_ = np.where(std > 0, std, 1.0)
        return self

    def transform(self, X: np.ndarray, dtype=np.float32) -> np.ndarray:
        X = np.asarray(X)
        out = np.empty(X.shape, dtype=dtype)
        step = max(1, STANDARDISER_CHUNK_BYTES // (8 * max(X.shape[1], 1)))
        for start in range(0, len(X), step):
            block = np.asarray(X[start:start + step], dtype=np.float64)
            out[start:start + step] = ((block - self.mean_) / self.scale_).astype(dtype)
        return out


class Readout:
    """Common base: fit(X, y) -> self; predict_proba(X); predict(X); classes_."""

    name = "readout"

    def __init__(self, params: dict | None = None, seed: int = 0, n_jobs: int = -1):
        self.params = dict(params or {})
        self.seed = int(seed)
        self.n_jobs = n_jobs
        self.classes_: np.ndarray | None = None

    def _check_fit_inputs(self, X, y) -> tuple[np.ndarray, np.ndarray]:
        X = np.asarray(X)
        y = np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
            raise ValueError(f"Expected X (n, d) and y (n,), got {X.shape} and {y.shape}")
        if X.dtype.kind == "f" and np.isnan(X).any():
            raise ValueError("X contains NaN; impute before fitting a readout")
        if (y < 0).any():
            raise ValueError("y contains negative (unlabelled) classes; drop them first")
        self.classes_ = np.unique(y)
        return X, y

    def fit(self, X, y) -> "Readout":
        raise NotImplementedError

    def predict_proba(self, X) -> np.ndarray:
        raise NotImplementedError

    def checked_proba(self, X) -> np.ndarray:
        """predict_proba(X), refusing NaN or infinite probabilities."""
        proba = self.predict_proba(X)
        if not np.isfinite(proba).all():
            raise FloatingPointError(f"{self.name}: predict_proba returned NaN or infinite values")
        return proba

    def predict_proba_full(self, X, n_classes: int, dtype=np.float32) -> np.ndarray:
        """(n, n_classes) probabilities over the fixed class list 0..n_classes-1;
        classes absent from the training labels get probability 0."""
        proba = self.checked_proba(X)
        if self.classes_.max(initial=-1) >= n_classes:
            raise ValueError(f"classes {self.classes_} do not fit into {n_classes} classes")
        full = np.zeros((len(proba), n_classes), dtype=dtype)
        full[:, self.classes_] = proba
        return full

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.checked_proba(X), axis=1)]


class LogRegReadout(Readout):
    """Standardised inputs + multinomial logistic regression (the linear probe)."""

    name = "logreg"

    def _features(self, X: np.ndarray) -> np.ndarray:
        return self.scaler_.transform(X)

    def fit(self, X, y) -> "LogRegReadout":
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.linear_model import LogisticRegression

        X, y = self._check_fit_inputs(X, y)
        self.scaler_ = Standardiser().fit(X)
        Z = self._fit_features(X)
        self.model_ = LogisticRegression(
            C=float(self.params.get("C", 1.0)), class_weight=CLASS_WEIGHT, solver="lbfgs",
            max_iter=int(self.params.get("max_iter", LOGREG_MAX_ITER)), tol=LOGREG_TOL,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            self.model_.fit(Z, y)
        self.converged_ = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        self.n_iter_ = int(np.max(self.model_.n_iter_))
        return self

    def _fit_features(self, X: np.ndarray) -> np.ndarray:
        return self._features(X)

    def predict_proba(self, X) -> np.ndarray:
        return self.model_.predict_proba(self._features(np.asarray(X)))


class RFFReadout(LogRegReadout):
    """Logistic regression on RFF_DIM fixed random Fourier features."""

    name = "rff"

    def _fit_features(self, X: np.ndarray) -> np.ndarray:
        d = X.shape[1]
        dim = int(self.params.get("dim", RFF_DIM))
        bandwidth = float(self.params.get("bandwidth", 1.0))
        rng = np.random.default_rng(self.seed)
        length = bandwidth * math.sqrt(d)
        self.W_ = (rng.standard_normal((d, dim)) / length).astype(np.float32)
        self.b_ = rng.uniform(0.0, 2.0 * math.pi, size=dim).astype(np.float32)
        return self._features(X)

    def _features(self, X: np.ndarray) -> np.ndarray:
        Z = self.scaler_.transform(X)
        out = np.empty((len(Z), self.W_.shape[1]), dtype=np.float32)
        scale = np.float32(math.sqrt(2.0 / self.W_.shape[1]))
        for start in range(0, len(Z), 65536):
            block = Z[start:start + 65536] @ self.W_
            block += self.b_
            np.cos(block, out=block)
            block *= scale
            out[start:start + 65536] = block
        return out


class BRFReadout(Readout):
    """Balanced random forest with the benchmark settings (inputs not scaled)."""

    name = "brf"

    def fit(self, X, y) -> "BRFReadout":
        from imblearn.ensemble import BalancedRandomForestClassifier

        X, y = self._check_fit_inputs(X, y)
        params = {**BRF_BENCHMARK_PARAMS, **self.params}
        self.model_ = BalancedRandomForestClassifier(**params, random_state=self.seed, n_jobs=self.n_jobs)
        self.model_.fit(X, y)
        return self

    def predict_proba(self, X) -> np.ndarray:
        return self.model_.predict_proba(np.asarray(X))


class MLPReadout(Readout):
    """One trained hidden layer (ReLU), class-weighted cross-entropy, AdamW."""

    name = "mlp"

    def _net(self, d: int, n_out: int):
        import torch

        hidden = int(self.params.get("hidden", 256))
        return torch.nn.Sequential(
            torch.nn.Linear(d, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, n_out)
        )

    def fit(self, X, y) -> "MLPReadout":
        import torch

        X, y = self._check_fit_inputs(X, y)
        self.scaler_ = Standardiser().fit(X)
        Z = torch.from_numpy(self.scaler_.transform(X))
        # map class values to 0..K-1 so that absent classes need no output
        targets = torch.from_numpy(np.searchsorted(self.classes_, y).astype(np.int64))
        n_out = len(self.classes_)
        weights = torch.tensor(class_balanced_weights(targets.numpy(), n_out), dtype=torch.float32)

        threads = torch.get_num_threads()
        deterministic = torch.are_deterministic_algorithms_enabled()
        torch.set_num_threads(int(self.params.get("threads", MLP_THREADS)))
        torch.use_deterministic_algorithms(True)
        try:
            gen = torch.Generator().manual_seed(self.seed)
            # torch's default init draws from the global RNG; fork it so that
            # fitting leaves the caller's RNG state untouched. All weights are
            # then re-initialised from the seeded generator.
            with torch.random.fork_rng(devices=[]):
                net = self._net(Z.shape[1], n_out)
            for layer in net:
                if isinstance(layer, torch.nn.Linear):
                    bound = 1.0 / math.sqrt(layer.in_features)
                    with torch.no_grad():
                        layer.weight.uniform_(-bound, bound, generator=gen)
                        layer.bias.uniform_(-bound, bound, generator=gen)
            opt = torch.optim.AdamW(net.parameters(), lr=float(self.params.get("lr", MLP_LR)),
                                    weight_decay=float(self.params.get("weight_decay", 0.0)))
            loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
            batch = int(self.params.get("batch", MLP_BATCH))
            epochs = int(self.params.get("epochs", MLP_EPOCHS))
            net.train()
            self.loss_curve_ = []
            for _ in range(epochs):
                order = torch.randperm(len(Z), generator=gen)
                total = 0.0
                for start in range(0, len(Z), batch):
                    idx = order[start:start + batch]
                    opt.zero_grad()
                    loss = loss_fn(net(Z[idx]), targets[idx])
                    loss.backward()
                    opt.step()
                    total += float(loss.detach()) * len(idx)
                self.loss_curve_.append(total / len(Z))
            net.eval()
        finally:
            torch.set_num_threads(threads)
            torch.use_deterministic_algorithms(deterministic)
        self.net_ = net
        return self

    def predict_proba(self, X) -> np.ndarray:
        import torch

        Z = torch.from_numpy(self.scaler_.transform(np.asarray(X)))
        out = []
        with torch.no_grad():
            for start in range(0, len(Z), 65536):
                out.append(torch.softmax(self.net_(Z[start:start + 65536]), dim=1).numpy())
        return np.concatenate(out).astype(np.float64)


_READOUTS = {cls.name: cls for cls in (LogRegReadout, RFFReadout, BRFReadout, MLPReadout)}


def make_readout(name: str, params: dict | None = None, seed: int = 0, n_jobs: int = -1) -> Readout:
    """Builds one of READOUT_NAMES with the given parameters and seed."""
    if name not in _READOUTS:
        raise ValueError(f"Unknown readout {name!r}; choose from {READOUT_NAMES}")
    return _READOUTS[name](params, seed=seed, n_jobs=n_jobs)
