"""Fit exponential-decay curves to the Gemeente Utrecht inspection history.

Two curves per wegvak, not one: a CROW observation is a pair of ordinals —
``ernst`` (L/M/E, how bad the damage is) and ``omvang`` (1/2/3, how much of the
segment it covers) — and the rest of the pipeline historically kept only the
omvang digit. Each dimension is fitted separately, so the output carries
``p1_ernst/p2_ernst`` and ``p1_omvang/p2_omvang`` per segment-series, ready for
``train_multitask.py --damage-kinds ernst,omvang``.

It only became possible when ``Inspectiedata wegdelen.xlsx`` arrived — a curve
fit needs an inspection *history*, and the asset export alone carries a single
survey per segment.

Usage:
    python scripts/build_curves_gemeente.py --output outputs/features_gemeente_curves.parquet
"""

import argparse
from pathlib import Path

import geopandas as gpd
import pandas as pd

from roadwear.clients import client_dir
from roadwear.clients.gemeente_utrecht import RAW, SLUG
from roadwear.constants import CROW_DIMENSION_MAPS
from roadwear.timeseries import (
    create_multitask_exponents_datasets,
    create_multitask_timeseries_datasets,
)

DAMAGE_COLS = {"rafeling": "Rafeling", "scheurvorming": "Scheurvorming"}
DIMENSIONS = ("omvang", "ernst")

ID_COL = "wegvakonderdeel_bgt_guid"
MAINTENANCE_YEAR_COL = "wegvakonderdeel_jaar_laatste_onderhoud"

# Carried onto every fitted curve so train.py has its feature matrix.
AUX_COLS: dict[str, type] = {
    "bgt_complexity": float,
    "ahn_min": float,
    "ahn_max": float,
    "ahn_diff": float,
    "tree_density": float,
    "intensity_p15": float,
    "intensity_p50": float,
    "intensity_p85": float,
    "wegvakonderdeel_gebruiksfunctie": str,
    "wegvakonderdeel_verhardingssoort": str,
    "wegvakonderdeel_grondsoort": str,
    "wegvakonderdeel_verhardingstype": str,
    MAINTENANCE_YEAR_COL: float,
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--reference", type=Path, default=Path("outputs/gemeente-utrecht/reference.parquet"))
    p.add_argument("--damage-kind", default="rafeling", choices=sorted(DAMAGE_COLS))
    p.add_argument("--primary-dimension", default="omvang", choices=DIMENSIONS,
                   help="dimension whose drops mark unrecorded maintenance and so split "
                        "the series (default: omvang)")
    p.add_argument("--reanchor-splits", action="store_true",
                   help="anchor each post-drop sub-series to its own inferred maintenance "
                        "date instead of the segment's recorded one (see "
                        "create_timeseries_datasets)")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    insp = pd.read_excel(client_dir(args.data_dir, SLUG) / RAW["inspections"])
    insp = insp.drop_duplicates(["GUID", "Inspectiedatum"])
    insp["datum_inspectie"] = pd.to_datetime(
        insp["Inspectiedatum"].astype(str), format="%Y%m%d", errors="coerce"
    )
    insp = insp.dropna(subset=["datum_inspectie"])
    insp = insp[insp["datum_inspectie"].dt.year.between(2011, 2025)]

    ref = pd.read_parquet(args.reference)
    df = insp.merge(ref, left_on="GUID", right_on=ID_COL, how="inner")
    print(f"{len(df)} inspections over {df[ID_COL].nunique()} segments")

    # create_timeseries_datasets expects a GeoDataFrame; geometry is unused by
    # the curve fit, so an empty geometry column keeps the contract without
    # paying to parse 3346 WKT polygons.
    gdf = gpd.GeoDataFrame(df.drop(columns=["geometry"]), geometry=gpd.GeoSeries([None] * len(df)))

    # Both dimensions are read off the *same* CROW column, just with different
    # maps — which is all create_multitask_timeseries_datasets needs.
    kind_col = DAMAGE_COLS[args.damage_kind]
    kinds = (args.primary_dimension, *(d for d in DIMENSIONS if d != args.primary_dimension))
    # ponytail: only the primary dimension's drops split the series. A drop in
    # ernst alone (E3 -> L3) leaves a non-monotone ernst series rather than a
    # new sub-series — read as inspector disagreement, not resurfacing. Split on
    # the pairwise max if that turns out to miss real maintenance events.
    ts = create_multitask_timeseries_datasets(
        gdf,
        damage_kinds=kinds,
        damage_kind_cols={d: kind_col for d in kinds},
        damage_maps=CROW_DIMENSION_MAPS,
        id_col=ID_COL,
        date_col="datum_inspectie",
        maintenance_year_col=MAINTENANCE_YEAR_COL,
        aux_cols=AUX_COLS,
        reanchor_splits=args.reanchor_splits,
    )
    print(f"{len(ts)} monotone segment-series over {ts[ID_COL].nunique()} segments")
    print(f"  series length: {ts['x_values'].map(len).describe().round(1).to_dict()}")

    out = create_multitask_exponents_datasets(ts, damage_kinds=kinds)
    for dim in kinds:
        fitted = out[f"p1_{dim}"].notna()
        print(f"curve fit converged ({dim}): {fitted.sum()}/{len(out)}")
        print(out.loc[fitted, [f"p1_{dim}", f"p2_{dim}"]].describe().round(4).to_string())

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.output, index=False)
    print(f"\nWrote {len(out)} curve rows ({len(kinds)} dimensions) -> {args.output}")


if __name__ == "__main__":
    main()
