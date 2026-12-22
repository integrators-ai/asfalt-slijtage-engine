"""Per-segment inspection-time-series → exponential-decay coefficients."""

from dataclasses import dataclass
from typing import Dict, List, Sequence, Union

import numpy as np
import pandas as pd
import geopandas as gpd
from tqdm.auto import tqdm

from roadwear.constants import DAMAGE_KIND_COLS, DAMAGE_MAPS, rafeling_map
from roadwear.curves import fit_curve


def _split_time_series(
    df: pd.DataFrame,
    date_col: str,
    value_col: str,
    min_diff_days: int,
    min_len: int = 2,
    split_on_drop: bool = True,
) -> List[pd.DataFrame]:
    """Split a sorted series into monotonically-non-decreasing segments.

    A new segment starts every time `value_col` drops. Adjacent rows closer
    than `min_diff_days` are dropped first.

    ``split_on_drop=False`` keeps the history whole. A drop is only evidence of
    resurfacing if the schouw is accurate; read as inspector disagreement it is
    noise, and splitting on it fits two curves to one surface. The two readings
    are not decidable from this data, so both are runnable.
    """
    df = df.sort_values(by=date_col)
    df = df[
        (df[date_col].diff().dt.days > min_diff_days) | (df[date_col].diff().isna())
    ]

    change_points = df[df[value_col].diff() < 0].index.tolist() if split_on_drop else []
    segments = []
    idx_list = list(df.index)
    start = 0
    for cp in change_points:
        pos = idx_list.index(cp)
        segments.append(df.iloc[start:pos])
        start = pos
    segments.append(df.iloc[start:])
    return [seg for seg in segments if len(seg) >= min_len]


def _anchor_date(
    segments: List[pd.DataFrame],
    seg_i: int,
    date_col: str,
    reanchor_splits: bool,
) -> tuple[pd.Timestamp, bool]:
    """Maintenance anchor for sub-series ``seg_i``; see ``create_timeseries_datasets``."""
    seg = segments[seg_i]
    if not (reanchor_splits and seg_i > 0):
        return seg["__maintenance_date"].iloc[0], False
    # The damage dropped between the previous sub-series and this one, so the
    # surface was renewed somewhere in that gap. The exact date is unrecorded;
    # the midpoint is the least-wrong point in the only interval it can lie in.
    prev_end = segments[seg_i - 1][date_col].max()
    return prev_end + (seg[date_col].min() - prev_end) / 2, True


def create_timeseries_datasets(
    gdf: gpd.GeoDataFrame,
    col_of_interest: str,
    map_dict: Dict[Union[str, float], int] = rafeling_map,
    id_col: str = "wegvakonderdeel_bgt_guid",
    date_col: str = "datum_inspectie",
    maintenance_year_col: str = "wegvakonderdeel_jaar_laatste_onderhoud",
    aux_cols: Dict[str, type] | None = None,
    min_diff_days: int = 7,
    reanchor_splits: bool = False,
    split_on_drop: bool = True,
) -> pd.DataFrame:
    """One row per BGT segment-segment, with `x_values` (months) and `y_values` (damage).

    ``x`` is anchored to the recorded maintenance date so training and inference
    share a coordinate system: ``x=0`` is the synthetic zero-damage anchor at
    the maintenance date itself, and each real inspection sits at
    ``(inspection_date − maintenance_date).months``.

    Segments are dropped when the maintenance year is missing/zero, or when any
    inspection in the segment predates the recorded maintenance (suggests a
    later maintenance event that isn't in this row).

    ``reanchor_splits`` fixes an inconsistency in the default behaviour. A drop
    in the damage value starts a new sub-series precisely because a drop is read
    as "the surface was renewed here" — but by default every sub-series is then
    anchored to the *same* recorded maintenance year, which is a per-segment
    attribute. A post-maintenance sub-series therefore gets a synthetic
    zero-damage point decades before its first reading (measured on gemeente
    Utrecht: sub-series anchored at x = 564–684 months, i.e. 47–57 years), which
    flattens its fit toward p2 = 0.

    With the flag on, sub-series 1..n are anchored to the midpoint between the
    last reading of the previous sub-series and their own first reading — the
    interval in which the unrecorded maintenance must have happened. Sub-series 0
    keeps the recorded date, since the event that started it predates the
    observation window and cannot be inferred.

    Off by default: it changes the training table for every caller, including the
    province pipeline whose published metrics were produced without it.

    ``split_on_drop=False`` turns the splitting off altogether, so each segment
    is one series however its score moves. It makes ``reanchor_splits`` moot:
    with no sub-series there is nothing to re-anchor.
    """
    aux_cols = aux_cols or {}
    df = gdf.copy()
    df[date_col] = pd.to_datetime(df[date_col], dayfirst=True, errors="coerce")
    df = df.dropna(subset=[date_col, col_of_interest, maintenance_year_col])
    df["dmg_value"] = df[col_of_interest].map(map_dict).astype(float)
    df = df.dropna(subset=["dmg_value"])
    df = df[df[maintenance_year_col] != 0]
    df["__maintenance_date"] = pd.to_datetime(
        df[maintenance_year_col].astype(int).astype(str), format="%Y"
    )

    records = []
    skipped_predates = 0
    reanchored = 0
    for guid, group in tqdm(df.groupby(id_col), desc="Building time-series datasets"):
        segments = _split_time_series(
            group, date_col, "dmg_value", min_diff_days, split_on_drop=split_on_drop
        )
        for seg_i, seg in enumerate(segments):
            maint_date, was_reanchored = _anchor_date(segments, seg_i, date_col, reanchor_splits)
            reanchored += was_reanchored
            months_since_maint = (seg[date_col] - maint_date).dt.days // 30

            if (months_since_maint < 0).any():
                skipped_predates += 1
                continue

            start_date, end_date = seg[date_col].min(), seg[date_col].max()
            y = seg["dmg_value"].tolist()
            x_values = [0] + [int(m) for m in months_since_maint]
            y_values = [0.0] + [float(v) for v in y]
            records.append(
                {
                    id_col: guid,
                    "start_date": start_date,
                    "end_date": end_date,
                    "x_values": x_values,
                    "y_values": y_values,
                    **{c: t(seg[c].iloc[0]) for c, t in aux_cols.items()},
                }
            )

    if skipped_predates:
        print(
            f"Dropped {skipped_predates} segments where inspection dates predated "
            f"the recorded maintenance year (likely later un-recorded maintenance)."
        )
    if reanchored:
        print(
            f"Re-anchored {reanchored} post-drop sub-series to their inferred "
            f"maintenance date instead of the segment's recorded one."
        )
    return pd.DataFrame(records)


def create_exponents_datasets(
    dataset: pd.DataFrame,
) -> pd.DataFrame:
    """Fit `exp_decay_2p` to every segment and expand coefficients to columns."""
    dataset = dataset.copy()
    dataset["x_values"] = dataset["x_values"].apply(np.asarray)
    dataset["y_values"] = dataset["y_values"].apply(np.asarray)

    coeffs = dataset.apply(
        lambda r: fit_curve(r["x_values"], r["y_values"]), axis=1
    )
    cols = ["p1", "p2"]
    coeffs_df = pd.DataFrame(coeffs.tolist(), columns=cols, index=dataset.index)
    return pd.concat([dataset, coeffs_df], axis=1)


def create_multitask_timeseries_datasets(
    gdf: gpd.GeoDataFrame,
    damage_kinds: Sequence[str],
    primary_kind: str | None = None,
    damage_kind_cols: Dict[str, str] = DAMAGE_KIND_COLS,
    damage_maps: Dict[str, Dict] = DAMAGE_MAPS,
    id_col: str = "wegvakonderdeel_bgt_guid",
    date_col: str = "datum_inspectie",
    maintenance_year_col: str = "wegvakonderdeel_jaar_laatste_onderhoud",
    aux_cols: Dict[str, type] | None = None,
    min_diff_days: int = 7,
    reanchor_splits: bool = False,
) -> pd.DataFrame:
    """Multi-kind variant of ``create_timeseries_datasets``.

    The first damage kind in ``damage_kinds`` (or ``primary_kind`` if set)
    drives the monotone split — rows where it is NaN are dropped. For every
    non-primary kind, NaN values are mapped to 0 ("damage type not assessed
    here, assume no damage"), so the resulting per-row table has aligned y
    series for every requested damage kind on the same x grid.

    Output columns: ``x_values``, ``y_values_<kind>`` for every kind in
    ``damage_kinds``, plus the standard id/date and ``aux_cols``.

    ``reanchor_splits`` behaves as in ``create_timeseries_datasets``.
    """
    if not damage_kinds:
        raise ValueError("damage_kinds is empty")
    primary_kind = primary_kind or damage_kinds[0]
    if primary_kind not in damage_kinds:
        raise ValueError(f"primary_kind={primary_kind!r} not in damage_kinds={list(damage_kinds)}")
    unknown = [k for k in damage_kinds if k not in damage_kind_cols]
    if unknown:
        raise ValueError(f"Unknown damage kinds: {unknown}. Known: {sorted(damage_kind_cols)}")

    aux_cols = aux_cols or {}
    df = gdf.copy()
    df[date_col] = pd.to_datetime(df[date_col], dayfirst=True, errors="coerce")
    df = df.dropna(subset=[date_col, maintenance_year_col])
    df = df[df[maintenance_year_col] != 0]

    primary_col = damage_kind_cols[primary_kind]
    df = df.dropna(subset=[primary_col])

    dmg_value_cols: Dict[str, str] = {k: f"__dmg_{k}" for k in damage_kinds}
    for kind in damage_kinds:
        src = damage_kind_cols[kind]
        mapped = df[src].map(damage_maps[kind])
        if kind == primary_kind:
            df = df.assign(**{dmg_value_cols[kind]: mapped}).dropna(
                subset=[dmg_value_cols[kind]]
            )
        else:
            df[dmg_value_cols[kind]] = mapped.fillna(0.0).astype(float)

    df["__maintenance_date"] = pd.to_datetime(
        df[maintenance_year_col].astype(int).astype(str), format="%Y"
    )

    primary_value_col = dmg_value_cols[primary_kind]
    records = []
    skipped_predates = 0
    reanchored = 0
    for guid, group in tqdm(
        df.groupby(id_col), desc=f"Building multitask time-series ({primary_kind} primary)"
    ):
        segments = _split_time_series(group, date_col, primary_value_col, min_diff_days)
        for seg_i, seg in enumerate(segments):
            maint_date, was_reanchored = _anchor_date(segments, seg_i, date_col, reanchor_splits)
            reanchored += was_reanchored
            months_since_maint = (seg[date_col] - maint_date).dt.days // 30
            if (months_since_maint < 0).any():
                skipped_predates += 1
                continue

            start_date, end_date = seg[date_col].min(), seg[date_col].max()
            x_values = [0] + [int(m) for m in months_since_maint]
            record = {
                id_col: guid,
                "start_date": start_date,
                "end_date": end_date,
                "x_values": x_values,
                **{c: t(seg[c].iloc[0]) for c, t in aux_cols.items()},
            }
            for kind in damage_kinds:
                ys = seg[dmg_value_cols[kind]].tolist()
                record[f"y_values_{kind}"] = [0.0] + [float(v) for v in ys]
            records.append(record)

    if skipped_predates:
        print(
            f"Dropped {skipped_predates} segments where inspection dates predated "
            f"the recorded maintenance year (likely later un-recorded maintenance)."
        )
    if reanchored:
        print(
            f"Re-anchored {reanchored} post-drop sub-series to their inferred "
            f"maintenance date instead of the segment's recorded one."
        )
    return pd.DataFrame(records)


def create_multitask_exponents_datasets(
    dataset: pd.DataFrame,
    damage_kinds: Sequence[str],
) -> pd.DataFrame:
    """Fit ``exp_decay_2p`` per damage kind; emit ``p1_<kind>, p2_<kind>``."""
    dataset = dataset.copy()
    dataset["x_values"] = dataset["x_values"].apply(np.asarray)
    for kind in damage_kinds:
        col = f"y_values_{kind}"
        if col not in dataset.columns:
            raise ValueError(f"Missing {col!r} — was {kind!r} included when building the timeseries?")
        dataset[col] = dataset[col].apply(np.asarray)

    for kind in damage_kinds:
        col = f"y_values_{kind}"
        coeffs = dataset.apply(
            lambda r, c=col: fit_curve(r["x_values"], r[c]), axis=1
        )
        cols = [f"p1_{kind}", f"p2_{kind}"]
        coeffs_df = pd.DataFrame(coeffs.tolist(), columns=cols, index=dataset.index)
        dataset = pd.concat([dataset, coeffs_df], axis=1)
    return dataset


# --- the current run of one segment, for inference -------------------------
#
# ``create_timeseries_datasets`` above builds a *training* table: every
# sub-series of every segment becomes a row to fit a curve on. Inference asks a
# narrower question — "which run is this segment on today, and where on it does
# today sit" — and only the last run can answer it. Same cutting, same
# anchoring, one object instead of a frame.

MIN_DIFF_DAYS = 7
MIN_POINTS = 2


@dataclass(frozen=True)
class Series:
    """One monotonically-non-decreasing run of readings for a segment."""

    index: int                 # 0 = the run anchored on the recorded maintenance date
    anchor: pd.Timestamp       # curve x = 0
    anchor_source: str         # 'recorded' | 'inferred_midpoint'
    months: list[float]        # x, including the synthetic 0 anchor
    scores: list[float]        # y, including the synthetic 0.0 at the anchor
    start: pd.Timestamp
    end: pd.Timestamp

    @property
    def observations(self) -> list[list[float]]:
        """The real readings only — the anchor is a modelling assumption, not data."""
        return [[m, s] for m, s in zip(self.months[1:], self.scores[1:])]


def split(
    history: pd.DataFrame,
    maintenance_year: float,
    reanchor: bool = True,
    min_diff_days: int = MIN_DIFF_DAYS,
) -> list[Series]:
    """One segment's readings (``inspected_on`` + ``score``) -> its runs.

    ``reanchor`` moves every run after the first onto the midpoint of the gap
    the unrecorded renewal must lie in — ``_anchor_date``'s rule, so inference
    cuts the history exactly as the training table was cut. It must match how
    the bundle was trained; the gemeente curve bundles are the ``_reanchored``
    ones.
    """
    if not maintenance_year or pd.isna(maintenance_year):
        return []
    recorded = pd.Timestamp(year=int(maintenance_year), month=1, day=1)

    history = history.copy()
    history["__maintenance_date"] = recorded
    runs = _split_time_series(
        history, "inspected_on", "score", min_diff_days, min_len=MIN_POINTS
    )

    out: list[Series] = []
    for i, run in enumerate(runs):
        anchor, moved = _anchor_date(runs, i, "inspected_on", reanchor)
        months = (run["inspected_on"] - anchor).dt.days // 30
        # A reading before its own anchor means the recorded year is wrong
        # (later maintenance the register missed). Same drop as the training path.
        if (months < 0).any():
            continue
        out.append(
            Series(
                index=i,
                anchor=anchor,
                anchor_source="inferred_midpoint" if moved else "recorded",
                months=[0.0] + [float(m) for m in months],
                scores=[0.0] + [float(v) for v in run["score"]],
                start=run["inspected_on"].min(),
                end=run["inspected_on"].max(),
            )
        )
    return out


def split_all(
    inspections: pd.DataFrame,
    maintenance_years: pd.Series,
    reanchor: bool = True,
) -> Dict[str, Series]:
    """segment_id -> its *current* run (the one whose anchor dates today's age).

    ``inspections`` is long: ``segment_id``, ``inspected_on``, ``score``, one
    damage kind. Segments with no usable run are absent; the caller falls back
    to the recorded maintenance year for those.
    """
    insp = inspections.copy()
    insp["inspected_on"] = pd.to_datetime(insp["inspected_on"])
    out: Dict[str, Series] = {}
    for sid, group in insp.groupby("segment_id", sort=False):
        runs = split(group, maintenance_years.get(sid), reanchor=reanchor)
        if runs:
            out[sid] = runs[-1]
    return out
