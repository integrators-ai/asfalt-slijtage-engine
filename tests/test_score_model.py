"""Self-check for the explode step — the one piece of non-trivial reshaping."""

import numpy as np
import pandas as pd

from roadwear.score_model import AGE_COL, SCORE_COL, explode_timeseries


def _frame():
    return pd.DataFrame({
        "wegvakonderdeel_bgt_guid": ["a", "b"],
        "x_values": [np.array([0, 12, 24]), np.array([0, 36])],
        "y_values_rafeling": [np.array([0.0, 1.0, 2.0]), np.array([0.0, 3.0])],
        "y_values_scheurvorming": [np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0])],
        "ahn_min": [1.5, 2.5],
    })


def test_drops_synthetic_anchor():
    out = explode_timeseries(_frame(), "rafeling")
    assert len(out) == 3, out
    assert out[AGE_COL].tolist() == [12.0, 24.0, 36.0]
    assert out[SCORE_COL].tolist() == [1.0, 2.0, 3.0]
    # segment-level features are carried onto every inspection row
    assert out["ahn_min"].tolist() == [1.5, 1.5, 2.5]
    # the y_values_* source columns must not survive into the feature table
    assert not [c for c in out.columns if c.startswith(("x_values", "y_values"))]


def test_keep_anchor_and_kind_selection():
    out = explode_timeseries(_frame(), "scheurvorming", drop_anchor=False)
    assert len(out) == 5
    assert out[SCORE_COL].tolist() == [0.0, 0.0, 1.0, 0.0, 1.0]


def test_single_task_layout_falls_back_to_y_values():
    df = _frame().rename(columns={"y_values_rafeling": "y_values"}).drop(columns=["y_values_scheurvorming"])
    out = explode_timeseries(df, "rafeling")
    assert out[SCORE_COL].tolist() == [1.0, 2.0, 3.0]


if __name__ == "__main__":
    test_drops_synthetic_anchor()
    test_keep_anchor_and_kind_selection()
    test_single_task_layout_falls_back_to_y_values()
    print("ok")
