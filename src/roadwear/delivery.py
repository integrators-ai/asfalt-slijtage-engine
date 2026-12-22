"""Guard rails for the delivered artefact.

The October delivery shipped a GeoJSON that put 2258 of 3341 segments at the
worst score, against an inspection record where 68% of observations are zero
damage. Nothing in the pipeline objected, and nothing in the file said which
model produced it. These two functions are what would have caught it.

Neither is a calibration proof. ``calibration_verdict`` is a smoke test for
the failure mode that actually occurred — a model trained on a filtered
sub-population and then applied to the whole network — not a statistical
claim about the forecast.
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from roadwear.constants import (
    SCORE_SCALE_MAX,
    SCORE_TO_DELIVERY_MAX,
    SCORE_TO_DELIVERY_MIN,
)

# Ratio of predicted to observed mean damage above which the artefact is
# refused. The shipped file was at 4.5x; a correctly trained curve model on
# the same data lands at 2.0x and the score model at 0.7x.
DEFAULT_MAX_RATIO = 2.0


def from_delivery_scale(value: np.ndarray) -> np.ndarray:
    """Invert ``to_delivery_scale``: the 1-9 delivery integer back to 0-3."""
    span = SCORE_TO_DELIVERY_MAX - SCORE_TO_DELIVERY_MIN
    return (np.asarray(value, dtype=float) - SCORE_TO_DELIVERY_MIN) / span * SCORE_SCALE_MAX


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def observed_mean(inspections_path: Path, damage_kind: str) -> tuple[float, int]:
    """Mean observed 0-3 score for ``damage_kind``, and how many inspections back it."""
    col = f"score_{damage_kind}"
    df = pd.read_parquet(inspections_path, columns=[col])
    series = df[col].dropna()
    if series.empty:
        raise ValueError(f"{inspections_path} has no non-null {col!r} to calibrate against.")
    return float(series.mean()), int(len(series))


def calibration_verdict(
    predicted_03: float,
    observed_03: float,
    n_observations: int,
    max_ratio: float = DEFAULT_MAX_RATIO,
) -> dict[str, Any]:
    """Compare the nearest-horizon predicted mean to the observed mean.

    The two populations are not identical — the observed mean is over
    inspections at every age, the prediction is over every segment at its
    current age plus one year — so this bounds gross miscalibration rather
    than measuring bias. ``max_ratio`` is deliberately loose for that reason.
    """
    ratio = predicted_03 / observed_03 if observed_03 > 0 else float("inf")
    return {
        "predicted_mean_0_3": round(predicted_03, 4),
        "observed_mean_0_3": round(observed_03, 4),
        "n_observations": n_observations,
        "ratio": round(ratio, 3),
        "max_ratio": max_ratio,
        "passed": bool(ratio <= max_ratio),
    }


def write_provenance(output: Path, payload: dict[str, Any]) -> Path:
    """Write ``<output>.provenance.json`` beside the artefact.

    A sidecar rather than extra GeoJSON properties: the 12-property delivery
    schema is agreed with the client and must not grow.
    """
    path = output.with_suffix(output.suffix + ".provenance.json")
    payload = {"written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **payload}
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path


__all__ = [
    "DEFAULT_MAX_RATIO",
    "calibration_verdict",
    "from_delivery_scale",
    "observed_mean",
    "sha256",
    "write_provenance",
]
