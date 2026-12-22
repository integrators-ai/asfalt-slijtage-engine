"""AHN raster discovery helpers."""

from pathlib import Path
from typing import List, Union


def find_ahn_files(
    ahn_dir: Union[str, Path],
    exclude: tuple[str, ...] = ("kaartbladindex.json",),
) -> List[Path]:
    """List AHN raster files in `ahn_dir`, skipping known index sidecars."""
    ahn_dir = Path(ahn_dir)
    if not ahn_dir.exists():
        return []
    return [f for f in sorted(ahn_dir.iterdir()) if f.name not in exclude]


# --- join ---------------------------------------------------------------
# AHN raster → BGT per-segment min/max/diff elevation.

from pathlib import Path
from typing import List, Union

import numpy as np
import rasterio
import geopandas as gpd
from rasterio.mask import mask as rio_mask
from tqdm.auto import tqdm

from roadwear.constants import TARGET_CRS

_AHN_NODATA_SENTINEL = 1e38


def match_ahn_to_bgt(
    bgt_gdf: gpd.GeoDataFrame,
    ahn_files: List[Union[str, Path]],
) -> gpd.GeoDataFrame:
    """For each BGT geometry, mask the AHN raster and record min/max elevation.

    Pre-creates `ahn_min`/`ahn_max`/`ahn_diff` columns with 0.0 so the schema is
    stable even when no AHN files are passed (e.g. raster data not yet staged).
    """
    result = bgt_gdf.copy()
    for col in ("ahn_min", "ahn_max", "ahn_diff"):
        result[col] = 0.0

    if not ahn_files:
        print(
            "\n" + "=" * 78 + "\n"
            "WARNING: no AHN raster files found.\n"
            "  ahn_min / ahn_max / ahn_diff will be 0 for every row, which "
            "removes\n"
            "  three of the model's numeric features and biases predictions "
            "toward the\n"
            "  training mean (flat 'lowest-clip-value' outputs across most "
            "roads).\n"
            "  Stage the AHN GeoTIFFs in data/AHN/ and re-run "
            "build_features.\n"
            + "=" * 78 + "\n"
        )
        return result.to_crs(TARGET_CRS)

    for raw_path in ahn_files:
        path = Path(raw_path)
        if not path.exists():
            print(f"Warning: AHN file not found: {path}")
            continue

        try:
            with rasterio.open(path) as terrain:
                t = terrain.transform
                bounds = [
                    t[2],
                    t[5] + terrain.height * t[4],
                    t[2] + terrain.width * t[0],
                    t[5],
                ]
                subset = bgt_gdf.cx[bounds[0] : bounds[2], bounds[1] : bounds[3]]

                for _, row in tqdm(
                    subset.iterrows(), desc=f"AHN {path.name}", total=len(subset)
                ):
                    try:
                        masked, _ = rio_mask(
                            terrain, [row.geometry.buffer(-0.01)], crop=True
                        )
                    except (IndexError, ValueError):
                        continue
                    if masked.size == 0:
                        continue
                    masked = np.where(masked > _AHN_NODATA_SENTINEL, np.nan, masked)
                    if np.all(np.isnan(masked)):
                        mn, mx = 0.0, 0.0
                    else:
                        mn, mx = float(np.nanmin(masked)), float(np.nanmax(masked))
                    result.loc[row.name, "ahn_min"] = mn
                    result.loc[row.name, "ahn_max"] = mx
                    result.loc[row.name, "ahn_diff"] = mx - mn
        except rasterio.errors.RasterioIOError as e:
            print(f"Error reading {path}: {e}")
            continue

    return result.to_crs(TARGET_CRS)
