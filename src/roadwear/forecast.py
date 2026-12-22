"""Trained bundle + contract tables -> one dense curve per wegvak.

    reference.parquet + inspections.parquet + <model>.joblib  ->  predictions

``inference.py`` answers "what does this curve read at this horizon". This
module answers the operational question behind it: *where on its curve does
each wegvak sit today, and what does the whole curve look like*. The output is
a dense sampling per segment, so whoever draws it needs to know nothing about
the model — which is what the dashboard consumes.

Three things it does that are easy to drop and wrong to drop:

* **Clipping.** ``p1 + exp(p2·x)`` is unbounded while the damage score is
  bounded 0-3, so a steep segment extrapolates to millions a few years past its
  last observation (measured: 6.9e6 at x=129). Every evaluated point is clipped
  to the scale. Clipping cannot move a value across a threshold *inside* the
  scale, so it costs no recall — see ``evaluation.py``.
* **Series cutting.** Age is measured from the current monotonic run's anchor,
  not from the recorded maintenance year — ``timeseries.split_all``.
* **Calibration onto the latest reading.** The regressor predicts coefficients
  from segment features only, so nothing makes the curve agree with the
  segment's own inspections. Left alone it puts segments at score 3 in 2025
  whose last six readings are all 0. The fix is ``curves.solve_shift``: a third
  parameter ``p3`` that slides the curve along the age axis until it passes
  through the newest reading.

  **The shift is a parameter, not a moved anchor.** An earlier version of this
  module moved the anchor DATE instead, which produced the same curve but two
  problems: a segment cleaner than a brand-new road inverted to an anchor in
  the future (measured: 45 province segments anchored in 2053 off a 2025
  survey, worked around with a clamp), and the arithmetic was this module's own
  rather than the one ``benchmark/methods/asfalt_ai.py`` scores. The anchor is
  now a fact — the maintenance date, or the inferred date of an unrecorded
  renewal — and p3 is the model's calibration, computed by the same function
  the benchmark's AI method calls. The dashboard's curve is therefore the
  curve the benchmark measured.
"""

import json
from typing import Any

import numpy as np
import pandas as pd

from roadwear.constants import SCORE_SCALE_MAX
from roadwear.curves import exp_decay_3p, solve_shift
from roadwear.inference import predict_coefficients
from roadwear.schema import (
    ID_COL,
    INSPECTION_DATE_COL,
    MAINTENANCE_YEAR_COL,
    score_col,
)
from roadwear.timeseries import Series, split_all
from roadwear.training import ModelBundle

# Every curve is drawn on the same absolute window around ``as_of``, so two
# segments' charts are comparable. The sampling grid is derived from it rather
# than hardcoded — see ``_grid``.
WINDOW_PAST_YEARS, WINDOW_FUTURE_YEARS = 10, 15
GRID_STEP_MONTHS = 12

HORIZON_YEARS = (1, 2, 5, 10)

OUTPUT_COLS = [
    "segment_id", "age_months",
    "score_now", "score_1y", "score_2y", "score_5y", "score_10y",
    "curve_form", "curve_params", "points", "observations",
]


def _grid(age: np.ndarray, earliest_observation: float) -> np.ndarray:
    """Plotting grid in months since the anchor, wide enough for every segment.

    Scores never come off this — only the drawn line does. Three things have to
    fall inside it or a segment renders with points outside its own curve:

    * the fixed window, ``age - WINDOW_PAST_YEARS`` back to
      ``age + WINDOW_FUTURE_YEARS`` forward,
    * the oldest reading, which levelling can push far negative (measured: -386),
    * the oldest segment's age (measured: 1023 months), which sets the far end.

    Derived rather than hardcoded because the first two hardcoded guesses
    (300, then 1200 months) were both silently short.
    """
    lo = min(earliest_observation, float(age.min()) - WINDOW_PAST_YEARS * 12)
    hi = float(age.max()) + WINDOW_FUTURE_YEARS * 12
    step = GRID_STEP_MONTHS
    return np.arange(np.floor(lo / step) * step, np.ceil(hi / step) * step + step, step)


def score_at(coefs: np.ndarray, p3: np.ndarray, months: np.ndarray) -> np.ndarray:
    """The calibrated curve at ``months``, clipped to the damage scale.

    ``coefs`` is the forest's (p1, p2); ``p3`` is the calibration shift. Clipping
    keeps the ORDERING of segments, which is the signal, and discards a
    magnitude the functional form cannot support.
    """
    raw = exp_decay_3p(months, coefs[:, 0], coefs[:, 1], p3)
    return np.clip(raw, 0.0, SCORE_SCALE_MAX)


def _long_inspections(inspections: pd.DataFrame, damage_kind: str) -> pd.DataFrame:
    """Contract inspections -> the (segment_id, inspected_on, score) triple."""
    col = score_col(damage_kind)
    if col not in inspections.columns:
        raise ValueError(
            f"inspections table has no {col!r} — "
            f"was {damage_kind!r} built into it?"
        )
    out = inspections[[ID_COL, INSPECTION_DATE_COL, col]].dropna()
    return out.rename(columns={
        ID_COL: "segment_id", INSPECTION_DATE_COL: "inspected_on", col: "score",
    }).sort_values(["segment_id", "inspected_on"])


def forecast(
    bundle: ModelBundle,
    reference: pd.DataFrame,
    inspections: pd.DataFrame | None,
    damage_kind: str,
    as_of: int,
    reanchor: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """One row per wegvak: its age today, its curve, and the readings behind it.

    ``inspections`` may be None for an inference-only client; every segment
    then anchors on its recorded maintenance year and nothing is levelled.
    """
    df = reference.reset_index(drop=True)
    if df.empty:
        raise ValueError("reference table is empty")

    missing = set(bundle.spec.all_cols) - set(df.columns)
    if missing:
        raise ValueError(f"reference table lacks model features: {sorted(missing)}")

    feats = df[list(bundle.spec.all_cols)].copy()
    feats[list(bundle.spec.categorical)] = feats[list(bundle.spec.categorical)].astype(str)
    coefs = predict_coefficients(bundle, feats)

    ids = df[ID_COL].astype(str)
    years = df[MAINTENANCE_YEAR_COL]

    runs: dict[str, Series] = {}
    if inspections is not None and not inspections.empty:
        runs = split_all(
            _long_inspections(inspections, damage_kind),
            years.set_axis(ids).rename_axis(None),
            reanchor=reanchor,
        )

    as_of_date = pd.Timestamp(year=as_of, month=1, day=1)
    anchors, anchor_source, last = [], [], []
    for sid, year in zip(ids, years):
        run = runs.get(sid)
        if run is None:
            anchors.append(
                pd.Timestamp(year=int(year), month=1, day=1)
                if year and not pd.isna(year)
                else pd.NaT
            )
            anchor_source.append("recorded")
            last.append((np.nan, np.nan))
        else:
            anchors.append(run.anchor)
            anchor_source.append(run.anchor_source)
            last.append(tuple(run.observations[-1]) if run.observations else (np.nan, np.nan))
    anchors = pd.Series(anchors, index=df.index)
    anchor_source = pd.Series(anchor_source, index=df.index)
    last_month, last_score = (np.array(v, dtype=float) for v in zip(*last))

    # Calibrate: p3 slides the curve along the age axis until it passes through
    # the newest reading. The newest is the binding one — a run is monotone by
    # construction, so it is both the most recent and the worst observation,
    # and the earlier readings are consistent with any curve that reaches them
    # no sooner. A segment with no usable run keeps p3 = 0, which is exactly
    # what the benchmark's AI0 variant scores.
    calibrated = np.isfinite(last_month) & np.isfinite(last_score)
    p3 = np.zeros(len(df), dtype=float)
    if calibrated.any():
        p3[calibrated] = solve_shift(
            coefs[calibrated, 0], coefs[calibrated, 1],
            last_score[calibrated], last_month[calibrated],
        )

    # The anchor does not move. It dates x = 0 on the curve's axis and is a
    # fact about the surface: the recorded maintenance date, or — for a run
    # after a drop in the readings — the inferred date of the renewal the
    # asset register missed. See the module docstring.
    age_raw = np.nan_to_num(
        ((as_of_date - anchors).dt.days / 30.0).to_numpy(dtype=float), nan=0.0
    )
    age = np.clip(age_raw, 0.0, None)

    # Observations sit at their true months since the anchor and need no
    # shifting: the calibration is inside the curve, so they plot on it as
    # they lie. The run-cutting already drops readings that predate their own
    # anchor, so the earliest is never negative.
    earliest = min(
        (runs[sid].observations[0][0] for sid in ids if sid in runs and runs[sid].observations),
        default=0.0,
    )
    # Derived from the unclipped age: a segment whose anchor sits after `as_of`
    # still needs the window around it drawn.
    months = _grid(age_raw, earliest)
    curve = np.column_stack(
        [score_at(coefs, p3, np.full(len(df), m)) for m in months]
    )

    out = pd.DataFrame({"segment_id": ids, "age_months": age})
    out["points"] = [
        json.dumps([[float(m), round(float(s), 4)] for m, s in zip(months, row)])
        for row in curve
    ]
    out["curve_form"] = "exp_decay_3p"
    out["curve_params"] = [
        json.dumps({
            "p1": round(float(row[0]), 8),
            "p2": round(float(row[1]), 8),
            # Months the curve is slid along the age axis to meet the segment's
            # newest reading. 0 = uncalibrated, i.e. the forest's curve as-is.
            "p3": round(float(shift), 4),
            "clip": [0.0, SCORE_SCALE_MAX],
            "anchor": None if pd.isna(a) else str(a.date()),
            "anchor_source": src,
            "calibrated_on": None if not cal else round(float(lm), 1),
            "series_index": runs[sid].index if sid in runs else None,
        })
        for row, sid, a, src, shift, cal, lm in zip(
            coefs, ids, anchors, anchor_source, p3, calibrated, last_month
        )
    ]
    # The readings the curve is comparable against, in curve coordinates.
    # Earlier runs belong to a surface that no longer exists.
    out["observations"] = [
        json.dumps(runs[sid].observations) if sid in runs else "[]"
        for sid in ids
    ]

    # Evaluated exactly, not interpolated off the plotting grid — a 12-month
    # grid costs ~0.03 of score in the steep region and clamps anything past
    # its edge.
    out["score_now"] = score_at(coefs, p3, age)
    for y in HORIZON_YEARS:
        out[f"score_{y}y"] = score_at(coefs, p3, age + y * 12)

    meta = {
        "n_segments": int(len(out)),
        "damage_kind": damage_kind,
        "as_of": as_of,
        "regressor": type(bundle.regressor).__name__,
        "keep_flat": bool(getattr(bundle, "keep_flat", False)),
        "n_with_series": int(sum(sid in runs for sid in ids)),
        "n_reanchored": int((anchor_source == "inferred_midpoint").sum()),
        "n_calibrated": int(calibrated.sum()),
        # Negative p3 = the curve slides back, i.e. the surface behaves YOUNGER
        # than its recorded age. That is the common case this exists to fix.
        "median_p3_months": round(float(np.median(p3[calibrated])), 1)
        if calibrated.any()
        else None,
        "clip": [0.0, SCORE_SCALE_MAX],
        "reanchor": bool(reanchor),
        "grid_months": [float(months[0]), float(months[-1])],
        "window": [as_of - WINDOW_PAST_YEARS, as_of + WINDOW_FUTURE_YEARS],
    }
    return out[OUTPUT_COLS], meta


__all__ = [
    "GRID_STEP_MONTHS",
    "HORIZON_YEARS",
    "OUTPUT_COLS",
    "WINDOW_FUTURE_YEARS",
    "WINDOW_PAST_YEARS",
    "forecast",
    "score_at",
]
