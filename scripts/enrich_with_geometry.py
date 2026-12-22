"""Attach BGT geometry to a predictions CSV and write a GeoJSON.

Usage:
    python scripts/enrich_with_geometry.py outputs/predictions.csv \\
        --output outputs/predictions.geojson
"""

import argparse
from pathlib import Path

import pandas as pd

from roadwear.clients import client_dir, shared_dir
from roadwear.clients.provincie_utrecht import RAW, SLUG
from roadwear.layers import bgt_paths
from roadwear.geometry import attach_bgt_geometry


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("predictions", type=Path)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--output", type=Path, default=Path("outputs/predictions.geojson"))
    p.add_argument(
        "--with-road-metadata",
        action="store_true",
        help="Also join the Weg / km-start / km-end columns from the damage report.",
    )
    args = p.parse_args()

    predictions = pd.read_csv(args.predictions, sep=";")
    bgt_files = [
        *bgt_paths(shared_dir(args.data_dir)),
    ]
    damage_file = (
        client_dir(args.data_dir, SLUG) / RAW["inspections"]
        if args.with_road_metadata
        else None
    )

    combined = attach_bgt_geometry(predictions, bgt_files, damage_file=damage_file)
    print(f"Matched {len(combined)} features (of {len(predictions)} predictions).")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    combined.to_crs("EPSG:4326").to_file(args.output, driver="GeoJSON")
    print(f"Wrote → {args.output}")


if __name__ == "__main__":
    main()
