"""B1 / B2 and their starred twins: the CROW 2002 decay curve as a method.

Four registered methods, one implementation, because they differ in exactly
two switches:

    B1   population lambda          exact deklaagtypen   (zoab dab sma emu ob)
    B2   lambda fitted at t0        exact deklaagtypen
    B1*  population lambda          benaderd deklaagtypen, spread fitted here
    B2*  lambda fitted at t0        benaderd deklaagtypen

``calibrated`` picks the lambda; ``starred`` picks which rows the method
answers for. The exact and starred variants answer for **disjoint** sets of
wegvakken — B1 returns NaN on a benaderd row and B1* returns NaN on an exact
one — so a starred result cannot be averaged in with an exact one by accident,
which is what the briefing demands. Pooling them would require deliberately
summing two methods' columns.

**What makes B1 interesting is that it is blind.** Every wegvak of the same
deklaagtype and the same age gets the identical curve: the only inputs are the
published constants and the age. So B1's R² *within* a deklaagtype is 0 by
construction. It is in the comparison as the published national prior, not as
a competitor. B2 is the same curve re-anchored on the one inspection the panel
allows, which is the only thing that lets two same-aged wegvakken differ.

**Scale.** CROW answers in surface shares; the panel answers in the 0-3
AsfaltAI damage score. The bridge is the briefing's Mappings §4: shares ->
CROW-146 code (``crow.classes.shares_to_class``) -> omvang digit
(``constants.CROW_OMVANG_MAP``), then linear interpolation inside the code's
own extent band so the result is continuous rather than four steps. The omvang
digit IS the AsfaltAI score — reusing that map is what keeps CROW and the
model on one scale instead of two scales that happen to share a range.
"""

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from roadwear.benchmark import mapping
from roadwear.benchmark.crow import (
    DEFAULT_ERNSTIG_THRESHOLD,
    PARAMS,
    SEVERITIES,
    CrowParams,
    class_to_shares,
    estimate_lambda,
    median,
    population_lambda,
    remaining_life,
    shares,
    shares_to_class,
)
from roadwear.benchmark.crow.classes import (
    _EXTENT_EDGES,
    _EXTENT_EDGES_ERNSTIG,
    _LICHT_MIN,
)
from roadwear.benchmark.methods import (
    MAX_PLAN_YEARS,
    PlanYear,
    plan_thresholds,
    register,
)
from roadwear.benchmark.pairs import (
    DEKLAAGTYPE_COL,
    DEKLAAG_GROUP_COL,
    WEGTYPE_GROUP_COL,
)
from roadwear.benchmark.panel import T0_AGE_YEARS, T0_CLASS, T0_DATE
from roadwear.constants import CROW_OMVANG_MAP, SCORE_SCALE_MAX
from roadwear.schema import MAINTENANCE_YEAR_COL

VERHARDINGSSOORT_COL = "wegvakonderdeel_verhardingssoort"
VERHARDINGSTYPE_COL = "wegvakonderdeel_verhardingstype"

# Below this the between-wegvak variance of lambda is treated as zero: the
# Gamma degenerates to a point mass and its median is lambda_bar itself.
# Dividing by it instead would send the Gamma shape to infinity.
_DEGENERATE_VARIANCE = 1e-12

_SEVERITY_OF_CODE = {"L": "licht", "M": "matig", "E": "ernstig"}


def continuous_score(
    sh: dict[str, float], ernstig_threshold: float = DEFAULT_ERNSTIG_THRESHOLD
) -> float:
    """A distribution of surface shares as a continuous 0-3 damage score.

    The discrete part is the briefing's mapping: the shares become a CROW-146
    code, and the code's omvang digit is the score. The continuous part is
    linear interpolation across the decisive severity's own extent band, so a
    wegvak that is 6% licht and one that is 29% licht are both "L1" to an
    inspector but 1.04 and 1.96 here. Without that, every CROW curve would be a
    four-step staircase and the R² against a 0-3 truth would be dominated by
    where the steps happen to fall.

    The bands are the ones ``crow.classes`` cuts the codes on, imported rather
    than restated so the two cannot drift apart. The top band (omvang 3) has no
    upper edge on a 0-3 scale, so it is flat at 3 — L3, M3 and E3 are all
    exactly 3.0.
    """
    code = shares_to_class(sh, ernstig_threshold)
    step = CROW_OMVANG_MAP[code]

    if code == "G":
        # G has no decisive severity. The distance to L1 is how close the licht
        # share is to its 5% presence floor, which keeps G continuous with L1.
        lo, hi, share = 0.0, _LICHT_MIN, sh["licht"]
    else:
        severity = _SEVERITY_OF_CODE[code[0]]
        edges = _EXTENT_EDGES_ERNSTIG if severity == "ernstig" else _EXTENT_EDGES
        if step >= 3:
            return float(SCORE_SCALE_MAX)
        lo, hi = edges[step - 1], edges[step]
        share = sh[severity]
        if severity == "ernstig" and step == 1:
            # E1 starts where ernstig is first detected at all, not at 0.
            lo = ernstig_threshold

    frac = 0.0 if hi <= lo else (share - lo) / (hi - lo)
    return float(np.clip(step + frac, 0.0, SCORE_SCALE_MAX))


def _source_key(soort: object, type_: object) -> str | None:
    """The deklaagtype as the SOURCE spells it, which is what B1* fits per.

    For a benaderd wegvak the resolved ``deklaagtype`` column holds the
    *reference* type (AD026 and AO both resolve to zoab), so grouping on it
    would pool a combination deklaag with a surface dressing. The source code
    is the finest grouping the contract offers and is the one that actually
    names a material without CROW parameters of its own.
    """
    if isinstance(soort, str) and soort in mapping.BY_VERHARDINGSSOORT:
        return soort
    if isinstance(type_, str) and type_ in mapping.BY_VERHARDINGSTYPE:
        return type_
    return None


def _construction_year(value: object) -> int | None:
    """Only zoab reads this, and only to pick its rafeling-free period."""
    try:
        year = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return year if year > 0 else None


@dataclass
class CrowCurve:
    """One CROW decay curve per wegvak, as a benchmark method."""

    code: str
    name: str
    calibrated: bool = False   # B2/B2*: lambda from the t0 observation
    starred: bool = False      # B1*/B2*: the benaderd group only
    bound: str = "middle"      # class_to_shares bound; "lower"/"upper" give the band
    supports_scores: bool = True
    available: bool = True
    _fitted: dict[str, CrowParams] = field(default_factory=dict, repr=False)
    _lambda_cache: dict[tuple, float] = field(default_factory=dict, repr=False)

    # --- fitting (B1* only) --------------------------------------------------

    def fit(self, panel, train_segments: pd.DataFrame) -> None:
        """Estimate the lambda spread per benaderd deklaagtype, on train folds only.

        A no-op for everything except B1*. B2* borrows only k1/k2/k3/Q/t_k from
        the reference type and gets its lambda from the wegvak's own t0, so the
        fitted spread never enters it; B1 and B2 use the published constants.

        **How the spread is estimated, which the briefing leaves open.** Each
        training wegvak's lambda is the maximum-likelihood fit to its single t0
        observation (``crow.model.estimate_lambda``); lambda_bar and s2_lambda
        are then the mean and sample variance of those estimates. That is
        method-of-moments on per-wegvak MLEs, not a hierarchical ML that
        integrates lambda out of the Gamma. It is chosen because it is exactly
        how ``CrowParams.gamma_shape_scale`` turns the published mean and
        variance into a Gamma, so the fitted and published parameter sets are
        constructed the same way and B1 and B1* stay comparable. With one
        observation per wegvak the per-wegvak MLE is noisy, which inflates
        s2_lambda — the fitted spread is an upper bound on the true
        between-wegvak spread, and B1*'s median is correspondingly pulled down.
        """
        if not (self.starred and not self.calibrated):
            return

        self._fitted.clear()
        rows = train_segments[train_segments[DEKLAAG_GROUP_COL].eq("benaderd")]
        keys = [
            _source_key(s, t)
            for s, t in zip(rows[VERHARDINGSSOORT_COL], rows[VERHARDINGSTYPE_COL])
        ]
        for key, block in rows.groupby(pd.Series(keys, index=rows.index), dropna=True):
            reference = PARAMS.get(block[DEKLAAGTYPE_COL].iloc[0])
            if reference is None:
                continue
            lambdas = [
                lam
                for lam in (self._t0_lambda(reference, row) for _, row in block.iterrows())
                if lam is not None
            ]
            # One wegvak gives a mean but no variance, and a Gamma needs both.
            if len(lambdas) < 2:
                continue
            lambda_bar = float(np.mean(lambdas))
            s2 = float(np.var(lambdas, ddof=1))
            if lambda_bar <= 0.0 or not np.isfinite(s2):
                continue
            self._fitted[str(key)] = replace(
                reference,
                name=f"{key}*",
                lambda_bar=lambda_bar,
                s2_lambda=max(s2, _DEGENERATE_VARIANCE),
            )

    # --- per-row resolution --------------------------------------------------

    def _params_for(self, row: pd.Series) -> CrowParams | None:
        """The parameter set this method answers with, or None for "not mine"."""
        is_benaderd = row[DEKLAAG_GROUP_COL] == "benaderd"
        if self.starred != is_benaderd:
            return None
        # B2* needs only k1/k2/k3/Q/t_k borrowed from the reference type, which
        # is what DEKLAAGTYPE_COL already holds for a benaderd row, so it works
        # without a fit. Only B1* needs the spread estimated here.
        if not self.starred or self.calibrated:
            return PARAMS.get(row[DEKLAAGTYPE_COL])
        key = _source_key(row[VERHARDINGSSOORT_COL], row[VERHARDINGSTYPE_COL])
        return self._fitted.get(str(key))

    def _t0_lambda(self, params: CrowParams, row: pd.Series) -> float | None:
        """Maximum-likelihood lambda from the wegvak's single t0 observation."""
        code, age = row[T0_CLASS], row[T0_AGE_YEARS]
        if not isinstance(code, str) or not np.isfinite(age):
            return None
        cy = _construction_year(row[MAINTENANCE_YEAR_COL])
        key = (params.name, code, round(float(age), 6), cy, self.bound)
        if key not in self._lambda_cache:
            observed = np.array([list(class_to_shares(code, self.bound).values())])
            self._lambda_cache[key] = estimate_lambda(
                params, np.array([float(age)]), observed, cy
            )
        return self._lambda_cache[key]

    def _lambda_for(self, params: CrowParams, row: pd.Series) -> float | None:
        if self.calibrated:
            return self._t0_lambda(params, row)
        # The MEDIAN of the Gamma, published for B1 and fitted for B1* — not
        # lambda_bar. See crow.model.population_lambda for why that is not a
        # rounding difference. A degenerate fitted spread has no Gamma, so the
        # point mass at lambda_bar IS the median.
        if params.s2_lambda <= _DEGENERATE_VARIANCE:
            return params.lambda_bar
        return population_lambda(params)

    # --- the two answers -----------------------------------------------------

    def scores(self, segments: pd.DataFrame, ages_years: np.ndarray) -> np.ndarray | None:
        age = np.asarray(ages_years, dtype=float)
        out = np.full(len(segments), np.nan)
        for i, (_, row) in enumerate(segments.iterrows()):
            params = self._params_for(row)
            if params is None or not np.isfinite(age[i]):
                continue
            lam = self._lambda_for(params, row)
            if lam is None:
                continue
            cy = _construction_year(row[MAINTENANCE_YEAR_COL])
            m = median(params, lam, float(age[i]), cy)
            sh = dict(zip(SEVERITIES, shares(params, m)))
            out[i] = continuous_score(sh)
        return out

    def planyear(self, segments: pd.DataFrame) -> PlanYear:
        """Year the guideline is reached, from the curve's own remaining life.

        ``no_end`` is the expected answer for dab at every age, not an error:
        dab's limit value Q = 1.52 lies below its first threshold k1 = 1.96, so
        the median stone loss never reaches any guideline. Those rows get
        ``year = NaN`` and ``no_end = True``; they must stay out of every
        average rather than being given a large number that would quietly drag
        a mean planjaar upward.

        A negative remaining life is kept, not floored: it says the guideline
        was already passed before t0, which is a real and reportable answer.

        MEASURED, and it looks like a contradiction until you see why.
        ``planyear`` reads the CROW guideline (5% ernstig, or the matig arm);
        ``scores`` reads the omvang digit of the CROW-146 code. These are not
        the same criterion. A dab curve asymptotes to a score of 2.07 — it
        crosses the 0-3 plan threshold of 2.0 at roughly age 22 — while its
        remaining life is None at every age, because score 2 means 30% LICHT
        and the guideline wants 5% ERNSTIG. Same root cause as the note on
        ``methods.PLAN_THRESHOLD``: the 0-3 score is omvang only and cannot see
        ernst. Do not reconcile the two columns by reading a planjaar off the
        score curve — that would silently replace the published guideline with
        a different one.
        """
        year = np.full(len(segments), np.nan)
        no_end = np.zeros(len(segments), dtype=bool)
        for i, (_, row) in enumerate(segments.iterrows()):
            params = self._params_for(row)
            age, t0 = row[T0_AGE_YEARS], row[T0_DATE]
            if params is None or not np.isfinite(age) or pd.isna(t0):
                continue
            lam = self._lambda_for(params, row)
            if lam is None:
                continue
            cy = _construction_year(row[MAINTENANCE_YEAR_COL])
            left = remaining_life(params, lam, float(age), row[WEGTYPE_GROUP_COL], cy)
            if left is None or left > MAX_PLAN_YEARS:
                # Past the horizon is the same answer as never, for planning.
                no_end[i] = True
                continue
            year[i] = t0.year + left
        return PlanYear(year=year, no_end=no_end)


B1 = register(CrowCurve("B1", "B1 — CROW populatiecurve"))
B2 = register(CrowCurve("B2", "B2 — CROW gekalibreerd per wegvak", calibrated=True))
B1_STAR = register(CrowCurve("B1*", "B1* — CROW populatiecurve (benaderd)", starred=True))
B2_STAR = register(
    CrowCurve(
        "B2*", "B2* — CROW gekalibreerd per wegvak (benaderd)",
        calibrated=True, starred=True,
    )
)

__all__ = ["B1", "B1_STAR", "B2", "B2_STAR", "CrowCurve", "continuous_score"]
