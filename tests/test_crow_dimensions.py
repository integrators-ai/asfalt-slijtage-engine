"""Self-check for the ernst/omvang split of a CROW code."""

import geopandas as gpd
import pandas as pd

from roadwear.constants import CROW_DIMENSION_MAPS, CROW_ERNST_MAP, CROW_OMVANG_MAP
from roadwear.timeseries import create_multitask_timeseries_datasets

ID = "wegvakonderdeel_bgt_guid"


def test_letter_is_ernst_and_digit_is_omvang():
    assert (CROW_ERNST_MAP["L3"], CROW_OMVANG_MAP["L3"]) == (1, 3)
    assert (CROW_ERNST_MAP["E1"], CROW_OMVANG_MAP["E1"]) == (3, 1)
    assert (CROW_ERNST_MAP["M2"], CROW_OMVANG_MAP["M2"]) == (2, 2)
    assert (CROW_ERNST_MAP["G"], CROW_OMVANG_MAP["G"]) == (0, 0)
    assert len(CROW_ERNST_MAP) == len(CROW_OMVANG_MAP) == 10


def _frame():
    """One segment whose ernst worsens while its omvang stays put: L1 -> E1."""
    rows = [("2014-06-01", "L1"), ("2016-06-01", "M1"), ("2021-06-01", "E1")]
    df = pd.DataFrame({
        ID: ["a"] * 3,
        "datum_inspectie": [d for d, _ in rows],
        "schade": [v for _, v in rows],
        "wegvakonderdeel_jaar_laatste_onderhoud": [2010.0] * 3,
    })
    return gpd.GeoDataFrame(df, geometry=gpd.GeoSeries([None] * 3))


def test_both_dimensions_are_fitted_on_one_x_grid():
    out = create_multitask_timeseries_datasets(
        _frame(),
        damage_kinds=("omvang", "ernst"),
        damage_kind_cols={"omvang": "schade", "ernst": "schade"},
        damage_maps=CROW_DIMENSION_MAPS,
        id_col=ID,
        date_col="datum_inspectie",
    )
    assert len(out) == 1
    row = out.iloc[0]
    # x[0] is the synthetic zero-damage anchor at the maintenance date
    assert len(row["x_values"]) == 4
    assert row["y_values_omvang"] == [0.0, 1.0, 1.0, 1.0]   # extent never grew
    assert row["y_values_ernst"] == [0.0, 1.0, 2.0, 3.0]    # severity did
    assert row["y_values_omvang"] != row["y_values_ernst"]


if __name__ == "__main__":
    test_letter_is_ernst_and_digit_is_omvang()
    test_both_dimensions_are_fitted_on_one_x_grid()
    print("ok")
