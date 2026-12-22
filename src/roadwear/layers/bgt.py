"""BGT (Basisregistratie Grootschalige Topografie) GML loader."""

from pathlib import Path
from typing import List, Union

import pandas as pd
import geopandas as gpd
from tqdm.auto import tqdm

from roadwear.constants import TARGET_CRS


def load_bgt_data(
    filepaths: List[Union[str, Path]],
    target_crs: str = TARGET_CRS,
) -> gpd.GeoDataFrame:
    """Read multiple BGT GML files, tag the source layer, and merge into one GeoDataFrame.

    `bgt_complexity` is the polyline length of the BGT geometry; downstream
    models use it as a coarse shape-complexity proxy.
    """
    gdfs = []
    for fp in tqdm(filepaths, desc="Loading BGT files"):
        path = Path(fp)
        if not path.exists():
            continue
        gdf = gpd.read_file(path)
        gdf["layer"] = path.stem
        gdf["bgt_source"] = path.stem.lower()
        gdf["bgt_complexity"] = gdf.geometry.length
        gdfs.append(gdf)

    if not gdfs:
        raise ValueError("No BGT data loaded.")

    combined = gpd.GeoDataFrame(pd.concat(gdfs, ignore_index=True))
    return combined.to_crs(target_crs)


# --- join ---------------------------------------------------------------
# Attribute-merge of damage inspections onto BGT geometries.

import pandas as pd
import geopandas as gpd

from roadwear.constants import TARGET_CRS


def match_damage_to_bgt(
    dmg_df: pd.DataFrame,
    bgt_gdf: gpd.GeoDataFrame,
    id_col_dmg: str = "wegvakonderdeel_bgt_guid",
    id_col_bgt: str = "lokaalID",
) -> gpd.GeoDataFrame:
    """Inner-merge damage records onto BGT geometries by ID."""
    if id_col_dmg not in dmg_df.columns:
        raise KeyError(f"Damage DataFrame missing column '{id_col_dmg}'")
    if id_col_bgt not in bgt_gdf.columns:
        raise KeyError(f"BGT GeoDataFrame missing column '{id_col_bgt}'")

    merged = bgt_gdf.merge(
        dmg_df,
        how="inner",
        left_on=id_col_bgt,
        right_on=id_col_dmg,
        suffixes=(None, None),
    )
    geo = gpd.GeoDataFrame(merged, geometry=bgt_gdf.geometry.name, crs=bgt_gdf.crs)
    return geo.to_crs(TARGET_CRS)
