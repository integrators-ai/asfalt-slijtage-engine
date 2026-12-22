"""Self-check for the GBOR re-anchor — the year fallback and the latest-wins rule."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_gbor_tables import (
    GBOR_CONSTRUCTION,
    GBOR_ID,
    GBOR_MAINTENANCE,
    RAW_ID,
    anchors,
    gbor_years,
    reanchor,
)

from roadwear.schema import (
    ID_COL,
    MAINTENANCE_SOURCE_COL,
    MAINTENANCE_YEAR_COL,
)


def _gbor():
    return pd.DataFrame({
        GBOR_ID: ["A", "B", "C", "D", "E"],
        GBOR_MAINTENANCE: [2020, 0, 0, 2015, 2024],
        GBOR_CONSTRUCTION: [1998, 2005, 1900, 1990, 4042],
    })


def test_year_falls_back_to_aanleg_and_records_which():
    out = gbor_years(_gbor(), max_year=2026)
    assert out["gbor_year"].tolist()[:2] == [2020, 2005]
    assert pd.isna(out["gbor_year"].iloc[2])
    assert out["gbor_year"].tolist()[3:] == [2015, 2024]
    assert list(out["gbor_source"]) == [
        "maintenance", "construction", None, "maintenance", "maintenance"
    ]


def test_sentinels_and_future_years_are_not_anchors():
    """1900 and 0 are 'not recorded'; 4042 is a typo. None may date a surface."""
    out = gbor_years(_gbor(), max_year=2026)
    assert pd.isna(out.loc[2, "gbor_year"])          # 0 / 1900
    assert out.loc[4, "gbor_year"] == 2024           # 4042 discarded, not kept


def test_latest_wins_when_two_gbor_rows_share_a_guid():
    gbor = pd.DataFrame({
        GBOR_ID: ["A", "B"],
        GBOR_MAINTENANCE: [2012, 2021],
        GBOR_CONSTRUCTION: [1990, 1990],
    })
    raw = pd.DataFrame({RAW_ID: ["A", "B"], ID_COL: ["g1", "g1"]})
    out = anchors(gbor, raw, max_year=2026)
    assert len(out) == 1
    assert out.loc[0, "gbor_year"] == 2021


def test_reanchor_scopes_and_overwrites_both_year_columns():
    table = pd.DataFrame({
        ID_COL: ["g1", "g2", "g3"],
        MAINTENANCE_YEAR_COL: [2001.0, 2002.0, 2003.0],
        MAINTENANCE_SOURCE_COL: ["maintenance"] * 3,
    })
    anchor = pd.DataFrame({
        ID_COL: ["g1", "g3"],
        "gbor_year": [2020, 1995],
        "gbor_source": ["maintenance", "construction"],
    })
    out = reanchor(table, anchor)

    assert list(out[ID_COL]) == ["g1", "g3"]                      # g2 out of scope
    assert list(out[MAINTENANCE_YEAR_COL]) == [2020.0, 1995.0]    # anchor moved
    assert list(out[MAINTENANCE_SOURCE_COL]) == ["maintenance", "construction"]
    assert "gbor_year" not in out.columns                          # contract-shaped
