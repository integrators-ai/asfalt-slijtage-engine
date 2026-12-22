"""Traffic-intensity loaders.

Two sources are supported and produce different (mutually exclusive) column sets:

- ``legacy``: per-segment workday counts split by vehicle class. Produces
  ``gem_werkdag_etmaal_{licht,middel,zwaar}``.
- ``fileradar``: AI-derived intensity percentiles per direction. Produces
  ``intensity_p{15,50,85}``.

Downstream code reads the column list from the loader return value rather than
hardcoding a schema, so a model trained on one source cannot be silently
applied to data from the other.
"""

from pathlib import Path
from typing import Literal, Tuple, Union

import geopandas as gpd

from roadwear.layers._util import clean_column_names


IntensitySource = Literal["legacy", "fileradar"]

LEGACY_INTENSITY_COLS: Tuple[str, ...] = (
    "gem_werkdag_etmaal_licht",
    "gem_werkdag_etmaal_middel",
    "gem_werkdag_etmaal_zwaar",
)

FILERADAR_INTENSITY_COLS: Tuple[str, ...] = (
    "intensity_p15",
    "intensity_p50",
    "intensity_p85",
)

_FILERADAR_RENAME = {
    "intwerkp15": "intensity_p15",
    "intwerkp50": "intensity_p50",
    "intwerkp85": "intensity_p85",
}


def load_intensity_legacy(filepath: Union[str, Path]) -> gpd.GeoDataFrame:
    """Load the per-segment workday LineString GeoJSON (vehicle-class columns)."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Intensity file not found: {path}")
    gdf = gpd.read_file(path, driver="GeoJSON")
    return clean_column_names(gdf)


def load_intensity_fileradar(filepath: Union[str, Path]) -> gpd.GeoDataFrame:
    """Load the Fileradar AI intensity GeoJSON (percentile columns).

    The file has one LineString per direction (``RIJRICHTNG`` H/T); both rows
    are kept so a downstream join sees both endpoints. Three corrections:

    - The file is tagged EPSG:4326 but its coordinates are RD New (EPSG:28992);
      the CRS is overridden to match the actual coordinate values.
    - ``-1`` is the sentinel for "no measurement"; rows with any sentinel in
      the percentile columns are dropped.
    - ``INTWERKP15/50/85`` renamed to ``intensity_p15/50/85``.
    """
    import numpy as np

    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Intensity file not found: {path}")
    gdf = gpd.read_file(path, driver="GeoJSON")
    gdf = clean_column_names(gdf)
    gdf = gdf.rename(columns=_FILERADAR_RENAME)

    if gdf.crs is None or str(gdf.crs).upper() == "EPSG:4326":
        sample_x = gdf.geometry.iloc[0].coords[0][0]
        if abs(sample_x) > 180:
            gdf = gdf.set_crs("EPSG:28992", allow_override=True)

    mask = np.ones(len(gdf), dtype=bool)
    for col in FILERADAR_INTENSITY_COLS:
        mask &= gdf[col] >= 0
    return gdf.loc[mask].reset_index(drop=True)


def load_intensity(
    source: IntensitySource, filepath: Union[str, Path]
) -> Tuple[gpd.GeoDataFrame, Tuple[str, ...]]:
    """Dispatcher: returns ``(gdf, value_cols)`` for the requested source."""
    if source == "legacy":
        return load_intensity_legacy(filepath), LEGACY_INTENSITY_COLS
    if source == "fileradar":
        return load_intensity_fileradar(filepath), FILERADAR_INTENSITY_COLS
    raise ValueError(f"Unknown intensity source: {source!r}")


# --- join ---------------------------------------------------------------
# Traffic-intensity → BGT spatial joins.
# 
# Two strategies are available:
# 
# - ``match_intensity_to_bgt_interp``: bilinear-interpolated raster lookup;
#   appropriate when intensity coverage is sparse (legacy workday-counts file).
# - ``match_intensity_to_bgt_sjoin``: ``sjoin_nearest`` with a max-distance
#   threshold; appropriate when intensity coverage is dense (Fileradar) and
#   the grid interpolation degenerates / is wasteful.

import numpy as np
import geopandas as gpd
from scipy.interpolate import griddata

from roadwear.constants import TARGET_CRS


def _linestring_to_points(
    gdf: gpd.GeoDataFrame,
    target_cols: tuple[str, ...],
) -> gpd.GeoDataFrame:
    """Sample start/mid/end vertices of each LineString as control points."""
    records = []
    for _, row in gdf.iterrows():
        if row.geometry.geom_type != "LineString":
            continue
        for frac in (0.0, 0.5, 1.0):
            pt = row.geometry.interpolate(frac, normalized=True)
            records.append({"geometry": pt, **{c: row[c] for c in target_cols}})
    return gpd.GeoDataFrame(records, crs=gdf.crs)


def _interpolate_to_grid(
    points: gpd.GeoDataFrame,
    value_col: str,
    grid_size: int = 1024,
    method: str = "linear",
):
    coords = np.array([(p.x, p.y) for p in points.geometry])
    values = points[value_col].to_numpy()
    x_min, y_min, x_max, y_max = points.total_bounds
    grid_x, grid_y = np.mgrid[
        x_min : x_max : grid_size * 1j,
        y_min : y_max : grid_size * 1j,
    ]
    grid_z = griddata(coords, values, (grid_x, grid_y), method=method)
    return grid_x[:, 0], grid_y[0, :], grid_z


def match_intensity_to_bgt_interp(
    intensity_df: gpd.GeoDataFrame,
    bgt_gdf: gpd.GeoDataFrame,
    target_cols: tuple[str, ...],
    grid_size: int = 1024,
) -> gpd.GeoDataFrame:
    """Vectorised bilinear-interp of intensity values onto BGT centroids.

    The original implementation iterated `bgt_gdf` row-by-row in Python and
    called `np.searchsorted` per row; this version computes all centroid
    indices in one shot.
    """
    points = _linestring_to_points(intensity_df.to_crs(bgt_gdf.crs), target_cols)

    grids: dict[str, np.ndarray] = {}
    x_axis = y_axis = None
    for col in target_cols:
        x_axis, y_axis, grid_z = _interpolate_to_grid(points, col, grid_size=grid_size)
        grids[col] = grid_z

    centroids = bgt_gdf.geometry.centroid
    cx = centroids.x.to_numpy()
    cy = centroids.y.to_numpy()

    x_idx = np.clip(np.searchsorted(x_axis, cx) - 1, 0, len(x_axis) - 1)
    y_idx = np.clip(np.searchsorted(y_axis, cy) - 1, 0, len(y_axis) - 1)

    in_bounds = (cx >= x_axis[0]) & (cx <= x_axis[-1]) & (cy >= y_axis[0]) & (cy <= y_axis[-1])

    result = bgt_gdf.copy()
    for col, grid_z in grids.items():
        sampled = grid_z[x_idx, y_idx]
        sampled = np.where(in_bounds, sampled, np.nan)
        result[col] = np.nan_to_num(sampled, nan=0.0)

    return result.to_crs(TARGET_CRS)


def match_intensity_to_bgt_sjoin(
    intensity_df: gpd.GeoDataFrame,
    bgt_gdf: gpd.GeoDataFrame,
    target_cols: tuple[str, ...],
    max_distance: float = 100.0,
) -> gpd.GeoDataFrame:
    """For each BGT geometry, copy ``target_cols`` from the nearest intensity line.

    When several intensity lines share a single BGT match (e.g. both
    directions of a road), values are averaged.
    """
    intensity = intensity_df.to_crs(bgt_gdf.crs)[[*target_cols, intensity_df.geometry.name]]

    bgt_keyed = bgt_gdf[[bgt_gdf.geometry.name]].copy()
    bgt_keyed["__bgt_idx"] = np.arange(len(bgt_gdf))

    joined = gpd.sjoin_nearest(
        bgt_keyed,
        intensity,
        how="left",
        max_distance=max_distance,
        distance_col="__intensity_dist",
    )
    agg = joined.groupby("__bgt_idx")[list(target_cols)].mean()
    agg = agg.reindex(np.arange(len(bgt_gdf)))

    result = bgt_gdf.copy()
    for col in target_cols:
        result[col] = agg[col].fillna(0.0).to_numpy()
    return result.to_crs(TARGET_CRS)
