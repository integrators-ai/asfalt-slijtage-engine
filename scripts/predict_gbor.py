"""Curve (exp_decay) predictions for a GBOR wegvakonderdeel export.

The GBOR Excel lists asset attributes but no geometry, so the joined features the
curve model needs (bgt_complexity, AHN, trees, intensity) are looked up per
wegvakonderdeel from a reference table built by build_features.py, via the BGT
guid in the inspection export.

Usage:
    python scripts/predict_gbor.py \\
        "data/provincie-utrecht/240226 Excel Textuur Scheuren PU 2026.xlsx" \\
        models/forecast_model_2p.joblib --as-of 2026 \\
        --output outputs/predictions_gbor_rafeling.csv
"""

import argparse
from pathlib import Path

import pandas as pd

from roadwear.constants import (
    DEFAULT_CLIP_MAX,
    DEFAULT_CLIP_MIN,
    DEFAULT_HORIZONS_MONTHS,
    DEFAULT_SCORE_DIVISOR,
)
from roadwear.inference import InferenceConfig, predict_forecasts
from roadwear.clients import client_dir
import roadwear.clients.provincie_utrecht as province
from roadwear.layers._util import load_damage_data
from roadwear.training import ModelBundle

ID = "wegvakonderdeel"
GUID = "wegvakonderdeel_bgt_guid"
YEAR = "wegvakonderdeel_jaar_laatste_onderhoud"


def maintenance_year(gbor: pd.DataFrame) -> pd.Series:
    """Jaar laatste onderhoud, falling back to Jaar van aanleg when 0/missing.

    A never-maintained segment has only its construction year; the curve's x=0
    is "last time the surface was new", which is what aanleg means for those.
    """
    year = gbor["Jaar laatste onderhoud"].replace(0, pd.NA)
    return year.fillna(gbor["Jaar van aanleg"].replace(0, pd.NA)).astype("Float64")


def build_reference(
    gbor: pd.DataFrame, inspections: pd.DataFrame, reference: pd.DataFrame
) -> pd.DataFrame:
    """One row per GBOR wegvakonderdeel, carrying the model's feature columns."""
    guids = inspections[[ID, GUID]].dropna().drop_duplicates(subset=[ID])
    # ponytail: first row per guid. Within-guid spread is small (bgt_complexity
    # std 39 on a mean of 246); aggregate per guid if that ever matters.
    features = reference.drop_duplicates(subset=[GUID])

    out = (
        gbor.rename(columns={"Wegvakonderdeel": ID})
        .assign(**{YEAR: maintenance_year(gbor).astype(float)})
        .merge(guids, on=ID, how="left")
        .merge(features.drop(columns=[YEAR, "geometry"]), on=GUID, how="left")
    )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gbor", type=Path, help="GBOR wegvakonderdeel Excel export")
    p.add_argument("model", type=Path, help=".joblib bundle from train.py")
    p.add_argument("--sheet", default="GBOR")
    p.add_argument("--reference", type=Path,
                   default=Path("outputs/provincie-utrecht/reference.parquet"))
    p.add_argument(
        "--inspections",
        type=Path,
        default=None,
        help="source of the wegvakonderdeel -> BGT guid mapping; defaults to the "
             "province adapter's inspection export",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--as-of", type=int, required=True, dest="as_of")
    p.add_argument("--score-divisor", type=float, default=DEFAULT_SCORE_DIVISOR)
    p.add_argument("--clip-min", type=int, default=DEFAULT_CLIP_MIN)
    p.add_argument("--clip-max", type=int, default=DEFAULT_CLIP_MAX)
    p.add_argument(
        "--horizons",
        type=lambda v: tuple(int(x) for x in v.split(",")),
        default=DEFAULT_HORIZONS_MONTHS,
    )
    args = p.parse_args()

    bundle = ModelBundle.load(args.model)
    gbor = pd.read_excel(args.gbor, sheet_name=args.sheet)
    ref = build_reference(
        gbor,
        load_damage_data(
            args.inspections
            or client_dir(Path("data"), province.SLUG) / province.RAW["inspections"]
        ),
        pd.read_parquet(args.reference),
    )

    feature_cols = list(bundle.spec.all_cols)
    usable = ref.dropna(subset=feature_cols + [YEAR])
    print(
        f"{len(gbor)} GBOR rows -> {ref[GUID].notna().sum()} matched a BGT guid "
        f"-> {len(usable)} have complete features"
    )

    out = predict_forecasts(
        bundle,
        usable,
        cfg=InferenceConfig(
            as_of_year=args.as_of,
            score_divisor=args.score_divisor,
            clip_min=args.clip_min,
            clip_max=args.clip_max,
            horizons_months=tuple(args.horizons),
        ),
        id_col=ID,
    )
    out = out.merge(usable[[ID, YEAR]].drop_duplicates(subset=[ID]), on=ID, how="left")
    out = (
        gbor[["Wegvakonderdeel", "Weg", "Onderdeeltype"]]
        .merge(out, left_on="Wegvakonderdeel", right_on=ID, how="left")
        .drop(columns=[ID])
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False, sep=";")
    print(f"Wrote {out['predicted_p1'].notna().sum()}/{len(out)} predictions → {args.output}")


if __name__ == "__main__":
    main()
