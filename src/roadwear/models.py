"""Registry of regression models to try for curve-coefficient prediction.

Every estimator here predicts the whole coefficient vector at once: the
single-task target is ``(p1, p2[, p3])`` and the multi-task target is the same
block stacked across D damage kinds. Both are multi-output regression problems,
so estimators that don't support multiple targets natively (the gradient-
boosting variants) are wrapped in ``MultiOutputRegressor``, which fits one copy
per target. The tree ensembles, linear models, KNN and the shallow MLP handle
multi-output on their own and are used directly.

``build_regressor(name, ...)`` is the single entry point used by
``training.fit_model`` and ``multitask.fit_multitask_model``; the CLI scripts
expose the registry keys via ``--models`` so a run can fit several and keep the
best on the held-out split.
"""

from __future__ import annotations

from typing import Callable

from sklearn.base import RegressorMixin
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from roadwear.multitask_mlp import MultiTaskMLPRegressor


def _random_forest(random_state: int, n_estimators: int) -> RegressorMixin:
    return RandomForestRegressor(n_estimators=n_estimators, random_state=random_state)


def _extra_trees(random_state: int, n_estimators: int) -> RegressorMixin:
    return ExtraTreesRegressor(n_estimators=n_estimators, random_state=random_state)


def _gradient_boosting(random_state: int, n_estimators: int) -> RegressorMixin:
    # GradientBoostingRegressor is single-output only — one booster per target.
    return MultiOutputRegressor(
        GradientBoostingRegressor(n_estimators=n_estimators, random_state=random_state)
    )


def _hist_gradient_boosting(random_state: int, n_estimators: int) -> RegressorMixin:
    # HistGradientBoostingRegressor is single-output only; max_iter ~ n_estimators.
    return MultiOutputRegressor(
        HistGradientBoostingRegressor(max_iter=n_estimators, random_state=random_state)
    )


def _linear(random_state: int, n_estimators: int) -> RegressorMixin:
    return LinearRegression()


def _ridge(random_state: int, n_estimators: int) -> RegressorMixin:
    return Ridge(random_state=random_state)


def _lasso(random_state: int, n_estimators: int) -> RegressorMixin:
    return Lasso(random_state=random_state)


def _knn(random_state: int, n_estimators: int) -> RegressorMixin:
    return KNeighborsRegressor()


def _mlp(random_state: int, n_estimators: int) -> RegressorMixin:
    # A very shallow net: one small hidden layer. MLPRegressor is natively
    # multi-output, so the same estimator serves the single- and multi-task
    # coefficient targets without a MultiOutputRegressor wrapper. n_estimators
    # is ignored (no such knob); the inputs are already scaled/one-hot encoded
    # upstream, which the optimiser needs.
    #
    # The targets are NOT pre-scaled, and the curve coefficients differ wildly
    # in variance (p1 ~ 1e-2, p2 ~ 1e-6 — a ~3000x gap). The net minimises
    # summed squared error across outputs, so without scaling the high-variance
    # coefficient dominates the loss and the low-variance one collapses to a
    # near-constant, tanking its per-target R². Wrapping in a
    # TransformedTargetRegressor with a StandardScaler puts every coefficient on
    # unit variance for the fit and inverse-transforms predictions back. The
    # tree/linear models are per-output scale-invariant and don't need this.
    net = MLPRegressor(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        solver="adam",
        max_iter=500,
        early_stopping=True,
        random_state=random_state,
    )
    return TransformedTargetRegressor(regressor=net, transformer=StandardScaler())


def _multitask_mlp(random_state: int, n_estimators: int) -> RegressorMixin:
    # Hard-parameter-sharing variant of _mlp: a shared trunk (32) branches into a
    # per-task hidden layer (8) plus a per-task linear head, so each damage kind
    # gets its own feature layer instead of sharing the whole stack. task_cols is
    # left None here and injected by build_regressor once the per-kind column
    # layout is known. Same TransformedTargetRegressor target scaling as _mlp —
    # the curve coefficients span ~3000x in variance (see _mlp).
    net = MultiTaskMLPRegressor(
        shared_hidden=(32,),
        task_hidden=(8,),
        activation="relu",
        max_iter=500,
        early_stopping=True,
        random_state=random_state,
    )
    return TransformedTargetRegressor(regressor=net, transformer=StandardScaler())


# Insertion order doubles as the default "all models" sweep order.
MODEL_BUILDERS: dict[str, Callable[..., RegressorMixin]] = {
    "random_forest": _random_forest,
    "extra_trees": _extra_trees,
    "gradient_boosting": _gradient_boosting,
    "hist_gradient_boosting": _hist_gradient_boosting,
    "linear": _linear,
    "ridge": _ridge,
    "lasso": _lasso,
    "knn": _knn,
    "mlp": _mlp,
    "multitask_mlp": _multitask_mlp,
}

MODEL_NAMES: tuple[str, ...] = tuple(MODEL_BUILDERS)
DEFAULT_MODEL = "random_forest"


def _set_task_cols(estimator: RegressorMixin, task_cols: list[list[int]]) -> None:
    """Inject per-task output-column groups into a MultiTaskMLPRegressor.

    The estimator may be wrapped in a TransformedTargetRegressor; in that case
    the inner regressor is set before fit, so the clone TTR makes at fit time
    inherits ``task_cols`` via get_params.
    """
    target = getattr(estimator, "regressor", estimator)
    if isinstance(target, MultiTaskMLPRegressor):
        target.set_params(task_cols=task_cols)


def build_regressor(
    name: str = DEFAULT_MODEL,
    *,
    random_state: int = 42,
    n_estimators: int = 100,
    task_cols: list[list[int]] | None = None,
) -> RegressorMixin:
    """Instantiate a multi-output-capable regressor by registry name.

    ``n_estimators`` is honoured by the tree/boosting ensembles and ignored by
    the linear models and KNN (which have no such knob). ``task_cols`` is the
    per-task output-column grouping and is only consumed by ``multitask_mlp``
    (ignored by every other model); pass it so the MLP's per-task branches line
    up with each damage kind's coefficient columns.
    """
    try:
        builder = MODEL_BUILDERS[name]
    except KeyError:
        raise ValueError(
            f"Unknown model {name!r}. Choose from: {', '.join(MODEL_NAMES)}"
        ) from None
    estimator = builder(random_state=random_state, n_estimators=n_estimators)
    if task_cols is not None:
        _set_task_cols(estimator, task_cols)
    return estimator


def resolve_model_names(value: str) -> list[str]:
    """Parse a ``--models`` value into a validated list of registry names.

    Accepts ``all`` (the full registry, in registry order) or a comma-separated
    subset, e.g. ``random_forest,gradient_boosting``. Order and de-duplication
    are preserved so the leaderboard reads in the order the user asked for.
    """
    raw = value.strip().lower()
    if raw == "all":
        return list(MODEL_NAMES)

    names: list[str] = []
    for part in value.split(","):
        name = part.strip()
        if not name or name in names:
            continue
        if name not in MODEL_BUILDERS:
            raise ValueError(
                f"Unknown model {name!r}. Choose from: {', '.join(MODEL_NAMES)}, all"
            )
        names.append(name)
    if not names:
        raise ValueError("No models given.")
    return names


__all__ = [
    "MODEL_BUILDERS",
    "MODEL_NAMES",
    "DEFAULT_MODEL",
    "build_regressor",
    "resolve_model_names",
]
