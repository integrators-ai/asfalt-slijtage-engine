"""Self-check for the GBOR -> reference join — the one non-trivial bit of predict_gbor."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from predict_gbor import GUID, ID, YEAR, build_reference, maintenance_year  # noqa: E402


def _gbor():
    return pd.DataFrame({
        "Wegvakonderdeel": ["A1", "A2", "A3"],
        "Jaar laatste onderhoud": [2016.0, 0.0, None],
        "Jaar van aanleg": [1990.0, 2001.0, 0.0],
    })


def test_maintenance_year_falls_back_to_aanleg():
    got = maintenance_year(_gbor()).tolist()
    assert got[:2] == [2016.0, 2001.0]
    assert pd.isna(got[2])  # neither year known -> dropped downstream


def test_build_reference_pulls_features_via_guid():
    inspections = pd.DataFrame({
        ID: ["A1", "A1", "A2"],  # one row per inspection, so guids repeat
        GUID: ["g1", "g1", "g2"],
    })
    reference = pd.DataFrame({
        GUID: ["g1", "g1", "g2"],
        "bgt_complexity": [200.0, 210.0, 300.0],
        YEAR: [1999.0, 1999.0, 1999.0],  # stale; the GBOR year must win
        "geometry": ["POINT (0 0)"] * 3,
    })

    out = build_reference(_gbor(), inspections, reference)

    assert len(out) == 3
    by_id = out.set_index(ID)
    assert by_id.loc["A1", "bgt_complexity"] == 200.0  # first row per guid
    assert by_id.loc["A2", "bgt_complexity"] == 300.0
    assert pd.isna(by_id.loc["A3", "bgt_complexity"])  # no guid -> dropped before predicting
    assert by_id[YEAR].tolist()[:2] == [2016.0, 2001.0]  # GBOR year, not the reference's
