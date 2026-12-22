"""Hard-parameter-sharing multi-task MLP for curve-coefficient prediction.

sklearn's ``MLPRegressor`` is a single fully-connected stack: every output
column flows through *all* hidden layers, so the only thing tasks don't share
is the final linear projection. That couples every damage kind's
representation, which is exactly what we sometimes want to avoid when two kinds
have conflicting gradients on the shared layer.

``MultiTaskMLPRegressor`` adds the missing degree of freedom: a *shared trunk*
of hidden layers feeds a *per-task branch* of hidden layers, each ending in its
own linear head. The canonical example is one shared layer of 32 neurons and
one task-specific layer of 8 neurons::

    MultiTaskMLPRegressor(shared_hidden=(32,), task_hidden=(8,), task_cols=...)

``task_cols`` is the list of output-column index groups, one per task — for the
multitask coefficient target that is ``[[0, 1], [2, 3], ...]`` (the (p1, p2)
block per damage kind). The groups must partition ``range(n_outputs)``. With
``task_cols=None`` every output is treated as a single task and the model
degenerates to an ordinary MLP of ``shared_hidden + task_hidden`` layers.

Pure numpy (full-batch Adam, He init) to keep the dependency surface at
scikit-learn + numpy. It implements the
sklearn estimator interface (``get_params``/``set_params`` via ``BaseEstimator``,
fitted attributes with a trailing underscore), so it slots into
``TransformedTargetRegressor`` and the ``roadwear.models`` registry like every
other regressor.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


def _he_init(rng: np.random.Generator, fan_in: int, fan_out: int) -> np.ndarray:
    return rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out))


class MultiTaskMLPRegressor(BaseEstimator, RegressorMixin):
    """Multi-output MLP with a shared trunk and per-task hidden branches.

    Parameters
    ----------
    shared_hidden:
        Sizes of the hidden layers every task flows through. ``()`` means the
        raw features feed straight into the per-task branches.
    task_hidden:
        Sizes of the hidden layers private to each task. ``()`` means each task
        has only a linear head on top of the shared trunk.
    task_cols:
        List of output-column index groups, one per task. Must partition
        ``range(n_outputs)``. ``None`` treats all outputs as a single task.
    activation:
        ``"relu"`` (default) or ``"tanh"`` for every hidden layer.
    learning_rate_init, max_iter, alpha:
        Adam step size, number of full-batch epochs, and L2 penalty on weights
        (not biases).
    early_stopping, validation_fraction, n_iter_no_change, tol:
        When ``early_stopping`` is set, hold out ``validation_fraction`` of the
        training rows and stop once validation loss fails to improve by ``tol``
        for ``n_iter_no_change`` consecutive epochs.
    random_state:
        Seed for weight init and the validation split.
    """

    def __init__(
        self,
        shared_hidden: Sequence[int] = (32,),
        task_hidden: Sequence[int] = (8,),
        task_cols: Sequence[Sequence[int]] | None = None,
        activation: str = "relu",
        learning_rate_init: float = 1e-2,
        max_iter: int = 500,
        alpha: float = 1e-4,
        early_stopping: bool = True,
        validation_fraction: float = 0.1,
        n_iter_no_change: int = 10,
        tol: float = 1e-4,
        random_state: int | None = None,
    ):
        self.shared_hidden = shared_hidden
        self.task_hidden = task_hidden
        self.task_cols = task_cols
        self.activation = activation
        self.learning_rate_init = learning_rate_init
        self.max_iter = max_iter
        self.alpha = alpha
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.tol = tol
        self.random_state = random_state

    # --- activation -------------------------------------------------------
    def _act(self, z: np.ndarray) -> np.ndarray:
        if self.activation == "relu":
            return np.maximum(z, 0.0)
        if self.activation == "tanh":
            return np.tanh(z)
        raise ValueError(f"Unknown activation {self.activation!r}; use 'relu' or 'tanh'.")

    def _act_grad(self, z: np.ndarray, a: np.ndarray) -> np.ndarray:
        """d activation / d preactivation, given pre-activation ``z`` and output ``a``."""
        if self.activation == "relu":
            return (z > 0.0).astype(z.dtype)
        return 1.0 - a**2  # tanh

    # --- topology bookkeeping --------------------------------------------
    def _resolve_task_cols(self, n_outputs: int) -> list[list[int]]:
        if self.task_cols is None:
            return [list(range(n_outputs))]
        groups = [list(g) for g in self.task_cols]
        flat = [c for g in groups for c in g]
        if sorted(flat) != list(range(n_outputs)):
            raise ValueError(
                f"task_cols must partition range({n_outputs}); got {self.task_cols!r}"
            )
        return groups

    def _init_params(self, n_features: int, n_outputs: int, rng: np.random.Generator) -> dict:
        """He-init every weight matrix; biases start at zero. Keyed for flat Adam state."""
        P: dict[str, np.ndarray] = {}

        # Shared trunk: n_features -> shared_hidden[0] -> ... -> shared_hidden[-1].
        dims = [n_features, *self.shared_hidden]
        for i in range(len(dims) - 1):
            P[f"s_W{i}"] = _he_init(rng, dims[i], dims[i + 1])
            P[f"s_b{i}"] = np.zeros(dims[i + 1])
        trunk_out = dims[-1]

        # Per-task branch: trunk_out -> task_hidden[...] -> len(cols) linear head.
        for t, cols in enumerate(self._groups):
            bdims = [trunk_out, *self.task_hidden, len(cols)]
            for i in range(len(bdims) - 1):
                P[f"t{t}_W{i}"] = _he_init(rng, bdims[i], bdims[i + 1])
                P[f"t{t}_b{i}"] = np.zeros(bdims[i + 1])
        return P

    # --- forward / backward ----------------------------------------------
    def _forward(self, X: np.ndarray, P: dict) -> tuple[np.ndarray, dict]:
        """Return (y_hat, cache). cache holds pre-activations + activations for backprop."""
        n_shared = len(self.shared_hidden)
        cache: dict = {"shared_pre": [], "shared_act": [], "task_pre": {}, "task_act": {}}

        a = X
        for i in range(n_shared):
            z = a @ P[f"s_W{i}"] + P[f"s_b{i}"]
            a = self._act(z)
            cache["shared_pre"].append(z)
            cache["shared_act"].append(a)
        trunk = a  # activation feeding every branch

        y_hat = np.zeros((X.shape[0], self._n_outputs))
        for t, cols in enumerate(self._groups):
            n_layers = len(self.task_hidden) + 1  # hidden branch layers + linear head
            pre_list, act_list = [], []
            b = trunk
            for i in range(n_layers):
                z = b @ P[f"t{t}_W{i}"] + P[f"t{t}_b{i}"]
                pre_list.append(z)
                # Last layer is the linear head (no activation).
                b = z if i == n_layers - 1 else self._act(z)
                act_list.append(b)
            cache["task_pre"][t] = pre_list
            cache["task_act"][t] = act_list
            y_hat[:, cols] = b
        cache["trunk"] = trunk
        cache["X"] = X
        return y_hat, cache

    def _backward(self, residual: np.ndarray, P: dict, cache: dict) -> dict:
        """Gradients of mean-over-samples summed-squared loss (+ L2) w.r.t. every param."""
        n = residual.shape[0]
        n_shared = len(self.shared_hidden)
        grads = {k: np.zeros_like(v) for k, v in P.items()}

        # Branches: backprop each task's residual through its private layers, and
        # accumulate the gradient arriving at the shared trunk activation.
        d_trunk = np.zeros_like(cache["trunk"])
        for t, cols in enumerate(self._groups):
            n_layers = len(self.task_hidden) + 1
            pre_list, act_list = cache["task_pre"][t], cache["task_act"][t]
            # Upstream gradient at this branch's output (the linear head).
            delta = residual[:, cols] / n
            for i in reversed(range(n_layers)):
                a_in = cache["trunk"] if i == 0 else act_list[i - 1]
                grads[f"t{t}_W{i}"] = a_in.T @ delta + self.alpha * P[f"t{t}_W{i}"]
                grads[f"t{t}_b{i}"] = delta.sum(axis=0)
                d_in = delta @ P[f"t{t}_W{i}"].T
                if i > 0:  # propagate through the branch's hidden activation
                    d_in = d_in * self._act_grad(pre_list[i - 1], act_list[i - 1])
                    delta = d_in
                else:  # i == 0: gradient flows into the shared trunk
                    d_trunk += d_in

        # Shared trunk: fold in the activation gradient, then backprop to the input.
        delta = d_trunk
        for i in reversed(range(n_shared)):
            delta = delta * self._act_grad(cache["shared_pre"][i], cache["shared_act"][i])
            a_in = cache["X"] if i == 0 else cache["shared_act"][i - 1]
            grads[f"s_W{i}"] = a_in.T @ delta + self.alpha * P[f"s_W{i}"]
            grads[f"s_b{i}"] = delta.sum(axis=0)
            delta = delta @ P[f"s_W{i}"].T
        return grads

    # --- fit / predict ----------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray) -> "MultiTaskMLPRegressor":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        self._n_outputs = y.shape[1]
        self._groups = self._resolve_task_cols(self._n_outputs)

        rng = np.random.default_rng(self.random_state)
        P = self._init_params(X.shape[1], self._n_outputs, rng)
        m = {k: np.zeros_like(v) for k, v in P.items()}
        v = {k: np.zeros_like(v) for k, v in P.items()}

        # Optional held-out validation split for early stopping.
        if self.early_stopping and X.shape[0] > 1:
            n_val = max(1, int(round(self.validation_fraction * X.shape[0])))
            perm = rng.permutation(X.shape[0])
            val_idx, tr_idx = perm[:n_val], perm[n_val:]
            X_tr, y_tr, X_val, y_val = X[tr_idx], y[tr_idx], X[val_idx], y[val_idx]
        else:
            X_tr, y_tr, X_val, y_val = X, y, None, None

        b1, b2, eps = 0.9, 0.999, 1e-8
        best_val, best_P, no_improve = np.inf, None, 0
        for t in range(1, self.max_iter + 1):
            y_hat, cache = self._forward(X_tr, P)
            grads = self._backward(y_hat - y_tr, P, cache)
            for k, g in grads.items():
                m[k] = b1 * m[k] + (1 - b1) * g
                v[k] = b2 * v[k] + (1 - b2) * (g * g)
                m_hat = m[k] / (1 - b1**t)
                v_hat = v[k] / (1 - b2**t)
                P[k] -= self.learning_rate_init * m_hat / (np.sqrt(v_hat) + eps)

            if X_val is not None:
                val_pred, _ = self._forward(X_val, P)
                val_loss = float(((val_pred - y_val) ** 2).mean())
                if val_loss < best_val - self.tol:
                    best_val, best_P, no_improve = val_loss, {k: w.copy() for k, w in P.items()}, 0
                else:
                    no_improve += 1
                    if no_improve >= self.n_iter_no_change:
                        break

        self.params_ = best_P if best_P is not None else P
        self.n_iter_ = t
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        y_hat, _ = self._forward(X, self.params_)
        return y_hat


__all__ = ["MultiTaskMLPRegressor"]
