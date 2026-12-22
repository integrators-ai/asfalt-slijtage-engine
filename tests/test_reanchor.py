"""Self-check for reanchor_splits — the one piece of non-obvious date arithmetic."""

import geopandas as gpd
import pandas as pd

from roadwear.timeseries import create_timeseries_datasets

ID = "wegvakonderdeel_bgt_guid"


def _frame():
    """One segment, recorded onderhoud 2010, whose damage drops after 2016.

    Readings: 2014 -> 1, 2016 -> 2, then 2021 -> 0, 2023 -> 0.
    The drop between 2016 and 2021 implies maintenance in that gap.
    """
    rows = [("2014-06-01", "L1"), ("2016-06-01", "L2"),
            ("2021-06-01", "G"), ("2023-06-01", "G")]
    df = pd.DataFrame({
        ID: ["a"] * 4,
        "datum_inspectie": [d for d, _ in rows],
        "schade": [v for _, v in rows],
        "wegvakonderdeel_jaar_laatste_onderhoud": [2010.0] * 4,
    })
    return gpd.GeoDataFrame(df, geometry=gpd.GeoSeries([None] * 4))


SEV = {"G": 0, "L1": 1, "L2": 2, "L3": 3}


def _build(reanchor):
    return create_timeseries_datasets(
        _frame(), "schade", map_dict=SEV, id_col=ID,
        date_col="datum_inspectie", reanchor_splits=reanchor,
    )


def test_split_happens_on_the_drop():
    out = _build(False)
    assert len(out) == 2, out          # one sub-series each side of the drop
    assert out.iloc[0]["y_values"] == [0.0, 1.0, 2.0]
    assert out.iloc[1]["y_values"] == [0.0, 0.0, 0.0]


def test_default_anchors_both_sub_series_to_the_recorded_year():
    first, second = _build(False).itertuples()
    # 2014 and 2016 are ~4 and ~6 years after the recorded 2010
    assert first.x_values == [0, 48, 73]   # months are dt.days // 30, so 6y = 73
    # the post-maintenance sub-series is stretched to 11+ years after 2010 --
    # the behaviour reanchor_splits exists to fix
    assert second.x_values[1] > 120, second.x_values


def test_reanchor_moves_later_sub_series_onto_the_inferred_date():
    first, second = _build(True).itertuples()
    # sub-series 0 is untouched: its own maintenance predates the window
    assert first.x_values == [0, 48, 73]   # months are dt.days // 30, so 6y = 73
    # the gap is 2016-06 -> 2021-06, so the inferred maintenance is ~2018-12;
    # the 2021 reading then sits ~30 months after it, not ~132
    assert 24 <= second.x_values[1] <= 36, second.x_values
    assert second.x_values[2] - second.x_values[1] == 24   # spacing preserved
    assert second.y_values == [0.0, 0.0, 0.0]              # values untouched


if __name__ == "__main__":
    test_split_happens_on_the_drop()
    test_default_anchors_both_sub_series_to_the_recorded_year()
    test_reanchor_moves_later_sub_series_onto_the_inferred_date()
    print("ok")
