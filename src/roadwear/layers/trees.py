"""Tree-asset GeoJSON loader."""

from pathlib import Path
from typing import Union

import geopandas as gpd


def load_trees_data(filepath: Union[str, Path]) -> gpd.GeoDataFrame:
    """Load the tree-points GeoJSON."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Trees file not found: {path}")
    gdf = gpd.read_file(path)
    if gdf.empty:
        raise ValueError("No tree data loaded.")
    return gdf


# --- join ---------------------------------------------------------------
# Tree-density (trees per 100m of road) via spatial-index sjoin.

import numpy as np
import geopandas as gpd

from roadwear.constants import TARGET_CRS


def match_trees_to_bgt(
    bgt_gdf: gpd.GeoDataFrame,
    trees_gdf: gpd.GeoDataFrame,
    buffer_m: float = 10.0,
) -> gpd.GeoDataFrame:
    """Count trees within `buffer_m` of each BGT geometry, normalised per 100m.

    The original implementation iterated BGT rows and did a `within(buffer)`
    scan over the whole trees layer per row (O(N·M)). This version buffers the
    BGT layer once and uses an indexed `sjoin` (O((N+M) log N)).
    """
    trees_gdf = trees_gdf.to_crs(bgt_gdf.crs)

    bgt_buffered = bgt_gdf[[bgt_gdf.geometry.name]].copy()
    bgt_buffered["__bgt_idx"] = np.arange(len(bgt_gdf))
    bgt_buffered["geometry"] = bgt_gdf.geometry.buffer(buffer_m)

    joined = gpd.sjoin(
        trees_gdf[[trees_gdf.geometry.name]],
        bgt_buffered,
        how="inner",
        predicate="within",
    )
    counts = joined.groupby("__bgt_idx").size()

    lengths = bgt_gdf.geometry.length.to_numpy()
    counts_arr = counts.reindex(np.arange(len(bgt_gdf)), fill_value=0).to_numpy()

    with np.errstate(divide="ignore", invalid="ignore"):
        density = np.where(lengths > 0, (counts_arr / lengths) * 100.0, 0.0)

    out = bgt_gdf.copy()
    out["tree_density"] = density
    return out.to_crs(TARGET_CRS)
