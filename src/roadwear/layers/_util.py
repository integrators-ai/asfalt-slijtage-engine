"""Generic readers shared across the national layer modules."""

from pathlib import Path
from typing import Union

import pandas as pd
import geopandas as gpd


def clean_column_names(
    df: pd.DataFrame | gpd.GeoDataFrame,
) -> pd.DataFrame | gpd.GeoDataFrame:
    """Lowercase column names and replace whitespace/newlines with underscores."""
    df = df.copy()
    df.columns = (
        df.columns.str.lower()
        .str.replace(r"\s+", "_", regex=True)
        .str.replace(r"\n", "_", regex=True)
    )
    return df


def load_damage_data(
    filepath: Union[str, Path],
    sheet_name: Union[str, int] = 0,
    engine: str = "xlrd",
) -> pd.DataFrame:
    """Load the global inspections .xls and standardise column names."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Damage file not found: {path}")
    df = pd.read_excel(path, sheet_name=sheet_name, engine=engine)
    return clean_column_names(df)
