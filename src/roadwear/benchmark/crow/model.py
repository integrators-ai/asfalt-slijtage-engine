"""The CROW 2002 rafeling decay model: pure math, no I/O, no pandas.

The model is one sentence. Stone loss over a segment's surface is normally
distributed with sigma = 1; ageing shifts its median right; three fixed
thresholds cut the distribution into geen / licht / matig / ernstig. So the
whole forecast reduces to "where is the median now", which is one number per
wegvak -- lambda -- on top of constants that are fixed per deklaagtype.

That one number is what ``estimate_lambda`` reads out of an inspection
history and what ``population_lambda`` supplies when there is no history.
"""

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import gamma, norm

from roadwear.benchmark.crow.params import GUIDELINES, CrowParams

# Order is load-bearing: every shares array and every observation matrix in
# this package is indexed by it.
SEVERITIES: tuple[str, ...] = ("geen", "licht", "matig", "ernstig")

# Bounds of the lambda search. The published lambda_bar values span
# 0.16 - 0.45, so 3 is far outside anything the study saw; the lower bound is
# a stand-in for "no measurable decay" rather than a real candidate.
LAMBDA_BOUNDS = (1e-4, 3.0)

# Floor under the log in the likelihood. Phi underflows to exactly 0 well
# before the optimiser gives up, and a single -inf there poisons the whole
# objective.
_LOG_FLOOR = 1e-300


def median(
    params: CrowParams,
    lam: float,
    age: float | np.ndarray,
    construction_year: int | None = None,
) -> float | np.ndarray:
    """Median stone loss m(t) at ``age`` years since construction."""
    t_k = params.t_k_for(construction_year)
    elapsed = np.clip(np.asarray(age, dtype=float) - t_k, 0.0, None)
    if params.linear:
        out = lam * elapsed
    else:
        out = params.Q * (1.0 - np.exp(-lam * elapsed))
    return float(out) if np.isscalar(age) or np.ndim(age) == 0 else out


def shares(params: CrowParams, m: float | np.ndarray) -> np.ndarray:
    """Share of surface per severity class, given the median stone loss.

    Returns a (..., 4) array ordered by ``SEVERITIES``. Rows sum to 1 by
    construction -- the four classes are a partition of the same normal.
    """
    m = np.asarray(m, dtype=float)
    c1 = norm.cdf(params.k1 - m)
    c2 = norm.cdf(params.k2 - m)
    c3 = norm.cdf(params.k3 - m)
    return np.stack([c1, c2 - c1, c3 - c2, 1.0 - c3], axis=-1)


def estimate_lambda(
    params: CrowParams,
    ages: np.ndarray,
    observed: np.ndarray,
    construction_year: int | None = None,
) -> float:
    """Maximum-likelihood lambda for one wegvak from its inspection history.

    ``ages`` is the surface age at each inspection; ``observed`` is a
    (n_inspections, 4) matrix of observed shares ordered by ``SEVERITIES``.
    The likelihood is multinomial with the observed shares as weights, which
    makes every inspection count equally regardless of segment area.
    """
    ages = np.asarray(ages, dtype=float)
    observed = np.asarray(observed, dtype=float).reshape(-1, 4)
    lo, hi = LAMBDA_BOUNDS

    # With no inspection past t_k the median is pinned at 0 whatever lambda
    # is, so the likelihood is exactly flat and the optimiser would return an
    # arbitrary interior point that reads like an estimate. Say "no decay
    # measured" instead.
    if not np.any(ages > params.t_k_for(construction_year)):
        return lo

    def negll(lam: float) -> float:
        m = median(params, lam, ages, construction_year)
        p = np.clip(shares(params, m), _LOG_FLOOR, None)
        return -float(np.sum(observed * np.log(p)))

    result = minimize_scalar(
        negll, bounds=(lo, hi), method="bounded", options={"xatol": 1e-10}
    )
    # An all-geen history drives lambda to the lower bound, and bounded Brent
    # does not reliably report a boundary optimum, so check the ends by hand.
    candidates = [lo, hi, float(result.x)]
    return min(candidates, key=negll)


def population_lambda(params: CrowParams) -> float:
    """Lambda for a wegvak with no inspection history.

    The MEDIAN of the fitted Gamma, not lambda_bar -- easy to get wrong and
    not a rounding difference. The Gamma is right-skewed, so the mean always
    sits above the typical wegvak, and how far depends entirely on the
    reported variance: emu (shape 168) has median 0.453 against a mean of
    0.454, while ob (shape 0.067) has median 0.00008 against 0.312. Feeding
    lambda_bar in here would age an uninspected ob road four thousand times
    too fast.
    """
    shape, scale = params.gamma_shape_scale()
    return float(gamma.ppf(0.5, a=shape, scale=scale))


def _critical_median(params: CrowParams, wegtype_group: str) -> float | None:
    """Lowest median stone loss at which the maintenance guideline is met.

    None when neither arm of the guideline is reachable at any median.
    """
    matig_max, ernstig_max = GUIDELINES[wegtype_group]
    candidates: list[float] = []

    # p_ernstig = 1 - Phi(k3 - m) rises monotonically in m, so its crossing
    # is closed form.
    candidates.append(params.k3 + float(norm.ppf(ernstig_max)))

    # p_matig is NOT monotone: it peaks at the midpoint of k2 and k3 and
    # decays again as the whole distribution slides into ernstig. Its ceiling
    # is 2*Phi((k3 - k2)/2) - 1, which for four of the five deklaagtypes is
    # below even the stricter 30% limit, so the matig arm is simply
    # unreachable for them. Only sma (k3 - k2 = 0.84) can trip it.
    peak_m = 0.5 * (params.k2 + params.k3)
    p_matig = lambda m: float(shares(params, m)[..., 2])  # noqa: E731
    if p_matig(peak_m) >= matig_max:
        candidates.append(
            brentq(lambda m: p_matig(m) - matig_max, 0.0, peak_m, xtol=1e-12)
        )

    return min(candidates) if candidates else None


def remaining_life(
    params: CrowParams,
    lam: float,
    current_age: float,
    wegtype_group: str,
    construction_year: int | None = None,
) -> float | None:
    """Years from ``current_age`` until the guideline is exceeded.

    None when it never is -- which is not a corner case: dab's limit value
    lies below its own first threshold, so dab has no end of life under this
    model at all. Negative means the guideline was already passed.
    """
    m_crit = _critical_median(params, wegtype_group)
    if m_crit is None:
        return None

    t_k = params.t_k_for(construction_year)
    if params.linear:
        age_at_crit = t_k + m_crit / lam
    else:
        # The median asymptotes to Q, so a threshold at or above Q is never
        # crossed however long the surface lies there.
        if m_crit >= params.Q:
            return None
        age_at_crit = t_k - np.log1p(-m_crit / params.Q) / lam

    return float(age_at_crit - current_age)


__all__ = [
    "LAMBDA_BOUNDS",
    "SEVERITIES",
    "estimate_lambda",
    "median",
    "population_lambda",
    "remaining_life",
    "shares",
]
