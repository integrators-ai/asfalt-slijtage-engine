"""Attach BGT geometry (and road metadata) to a predictions table → GeoDataFrame."""

from pathlib import Path
from typing import List, Union

import pandas as pd
import geopandas as gpd

from roadwear.layers.bgt import load_bgt_data
from roadwear.layers._util import load_damage_data


def attach_bgt_geometry(
    predictions: pd.DataFrame,
    bgt_files: List[Union[str, Path]],
    damage_file: Union[str, Path] | None = None,
    id_col: str = "wegvakonderdeel_bgt_guid",
    id_col_bgt: str = "lokaalID",
) -> gpd.GeoDataFrame:
    """Inner-join predictions onto BGT geometries; optionally enrich with road #/km from damage report."""
    bgt = load_bgt_data(bgt_files)

    enriched = predictions
    road_cols: list[str] = []
    if damage_file is not None:
        dmg = load_damage_data(damage_file)
        keep = {
            "weg": "road_nr",
            "wegvak_begin_kilometer_km": "road_km_start",
            "wegvak_eind_kilometer_km": "road_km_end",
        }
        present = [c for c in keep if c in dmg.columns]
        if present:
            road = dmg[[id_col] + present].drop_duplicates(subset=id_col, keep="first")
            road = road.rename(columns=keep)
            road_cols = [keep[c] for c in present]
            enriched = enriched.merge(road, on=id_col, how="left")

    combined = bgt.merge(enriched, left_on=id_col_bgt, right_on=id_col, how="inner")
    cols = ["geometry", *road_cols, *[c for c in enriched.columns if c in combined.columns]]
    return combined[cols]
