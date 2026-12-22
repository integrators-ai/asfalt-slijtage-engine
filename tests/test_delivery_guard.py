"""Self-check for the delivery guard rails.

These exist because the October delivery shipped a file whose predicted damage
was 4.5x the inspection record, with nothing in the pipeline objecting.
"""

import json

import numpy as np
import pandas as pd
import pytest

from roadwear.delivery import (
    calibration_verdict,
    from_delivery_scale,
    observed_mean,
    sha256,
    write_provenance,
)

# to_delivery_scale lives in the script, not the library; inline its inverse's
# counterpart here so the round-trip is pinned from both ends.
from roadwear.constants import SCORE_SCALE_MAX, SCORE_TO_DELIVERY_MAX, SCORE_TO_DELIVERY_MIN


def _to_delivery(score):
    span = SCORE_TO_DELIVERY_MAX - SCORE_TO_DELIVERY_MIN
    return SCORE_TO_DELIVERY_MIN + np.asarray(score) / SCORE_SCALE_MAX * span


def test_delivery_scale_round_trips():
    raw = np.array([0.0, 0.5, 1.66, 3.0])
    assert np.allclose(from_delivery_scale(_to_delivery(raw)), raw)


def test_scale_endpoints_map_to_the_agreed_range():
    assert from_delivery_scale(np.array([1.0]))[0] == 0.0
    assert from_delivery_scale(np.array([9.0]))[0] == SCORE_SCALE_MAX


def test_the_shipped_october_ratio_would_have_been_refused():
    # predicted 1.80 against an observed 0.40 is the file that went out.
    v = calibration_verdict(1.80, 0.3999, 17711, max_ratio=2.0)
    assert not v["passed"]
    assert v["ratio"] == pytest.approx(4.5, abs=0.05)


def test_the_score_model_passes():
    v = calibration_verdict(0.2732, 0.3999, 17711, max_ratio=2.0)
    assert v["passed"]
    assert v["ratio"] < 1.0


def test_the_limit_is_inclusive():
    v = calibration_verdict(0.8, 0.4, 100, max_ratio=2.0)
    assert v["ratio"] == 2.0
    assert v["passed"], "a ratio exactly at the limit must pass, not fail"


def test_zero_observed_mean_fails_rather_than_dividing_by_zero():
    v = calibration_verdict(0.5, 0.0, 10, max_ratio=2.0)
    assert v["ratio"] == float("inf")
    assert not v["passed"]


def test_observed_mean_reads_the_right_kind(tmp_path):
    p = tmp_path / "insp.parquet"
    pd.DataFrame(
        {"score_rafeling": [0.0, 1.0, 2.0, None], "score_scheurvorming": [3.0, 3.0, 3.0, 3.0]}
    ).to_parquet(p)

    mean, n = observed_mean(p, "rafeling")
    assert mean == pytest.approx(1.0)
    assert n == 3, "NaN inspections must not count toward n"

    assert observed_mean(p, "scheurvorming")[0] == pytest.approx(3.0)


def test_observed_mean_refuses_an_all_null_column(tmp_path):
    p = tmp_path / "insp.parquet"
    pd.DataFrame({"score_rafeling": [None, None]}).to_parquet(p)
    with pytest.raises(ValueError, match="score_rafeling"):
        observed_mean(p, "rafeling")


def test_provenance_sidecar_sits_beside_the_artefact(tmp_path):
    out = tmp_path / "delivery.geojson"
    out.write_text("{}")

    path = write_provenance(out, {"model": {"path": "m.joblib"}, "n_features": 3341})

    assert path.name == "delivery.geojson.provenance.json"
    payload = json.loads(path.read_text())
    assert payload["n_features"] == 3341
    assert "written_at" in payload


def test_sha256_distinguishes_two_models(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"model-a")
    b.write_bytes(b"model-b")
    assert sha256(a) != sha256(b)
    assert len(sha256(a)) == 64
