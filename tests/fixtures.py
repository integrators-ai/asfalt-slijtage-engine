"""Synthetic contract tables, so the repo is runnable without the 43 GB of data.

The real national layers (8 GB BGT, 35 GB AHN) cannot be committed and cannot
be downloaded quickly, which means nothing in this repo could be exercised
end to end by anyone who does not already have them. These generators produce
tables that satisfy ``roadwear.schema``, which gives three things:

* a contract test — if the schema and the adapters drift apart, this breaks;
* a demo any reader can run (``python tests/fixtures.py``);
* an executable specification of what a new client adapter must return.

The numbers are plausible, not real. Damage rises with age and with traffic
intensity, because a fixture where the label is pure noise would let a broken
feature pipeline pass.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from roadwear.schema import (
    AGE_COL,
    AREA_COL,
    DELIVERY_OPTIONAL_COLS,
    GEOMETRY_COL,
    ID_COL,
    INSPECTION_DATE_COL,
    INSPECTION_YEAR_COL,
    MAINTENANCE_SOURCE_COL,
    MAINTENANCE_YEAR_COL,
    SCORE_COL,
    class_col,
    score_col,
)

# CROW-146 classes in score order, so a synthetic score maps back to a class.
CLASS_BY_SCORE = {0: "G", 1: "L1", 2: "L2", 3: "M3"}

GEBRUIKSFUNCTIE = ("2GO", "2SW", "2ET", "7FP")
VERHARDINGSTYPE = ("AD", "AZ", "AO", "EB")
VERHARDINGSSOORT = ("AD006", "AD016", "AZ001", "EB001")
DAMAGE_KINDS = ("rafeling", "scheurvorming")


def make_reference(n: int = 200, seed: int = 0) -> pd.DataFrame:
    """A schema-valid reference table: one row per synthetic wegvak."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(136_000, 141_000, n)
    y = rng.uniform(452_000, 457_000, n)
    ahn_min = rng.uniform(-1.0, 8.0, n)

    return pd.DataFrame({
        ID_COL: [f"SYN.{i:06d}" for i in range(n)],
        "bgt_complexity": rng.uniform(20, 600, n),
        AREA_COL: rng.uniform(15, 2_500, n),
        "ahn_min": ahn_min,
        "ahn_max": ahn_min + rng.uniform(0.1, 2.5, n),
        "ahn_diff": rng.uniform(0.1, 2.5, n),
        "tree_density": rng.uniform(0, 12, n),
        "intensity_p15": rng.uniform(100, 6_000, n),
        "intensity_p50": rng.uniform(200, 9_000, n),
        "intensity_p85": rng.uniform(300, 14_000, n),
        "wegvakonderdeel_gebruiksfunctie": rng.choice(GEBRUIKSFUNCTIE, n),
        "wegvakonderdeel_verhardingstype": rng.choice(VERHARDINGSTYPE, n),
        "wegvakonderdeel_verhardingssoort": rng.choice(VERHARDINGSSOORT, n),
        # 100% null, exactly as the gemeente export leaves it.
        "wegvakonderdeel_grondsoort": np.nan,
        MAINTENANCE_YEAR_COL: rng.integers(1985, 2021, n).astype(float),
        MAINTENANCE_SOURCE_COL: "maintenance",
        "road_nr": [f"N{rng.integers(100, 999)}" for _ in range(n)],
        "road_km_start": np.round(rng.uniform(0, 60, n), 3),
        "road_km_end": np.round(rng.uniform(0, 60, n), 3),
        GEOMETRY_COL: [
            f"LINESTRING ({a} {b}, {a + 40} {b + 25})" for a, b in zip(x, y)
        ],
    })


def make_inspections(
    reference: pd.DataFrame, per_segment: int = 5, seed: int = 0
) -> pd.DataFrame:
    """A schema-valid inspections table derived from ``reference``.

    Damage is driven by age and traffic so the fixture has real signal: a
    feature pipeline that drops or shuffles a column shows up as a collapse in
    the score model's held-out spearman, not as a silent pass.
    """
    rng = np.random.default_rng(seed)
    ref = reference.drop(columns=[GEOMETRY_COL, *DELIVERY_OPTIONAL_COLS])

    rows = []
    for offset in range(per_segment):
        block = ref.copy()
        block[INSPECTION_YEAR_COL] = 2025 - (per_segment - 1 - offset) * 3
        rows.append(block)
    df = pd.concat(rows, ignore_index=True)

    # mid-year inspections, so horizon arithmetic is exercised on real dates
    df[INSPECTION_DATE_COL] = pd.to_datetime(
        df[INSPECTION_YEAR_COL].astype(int).astype(str) + "-06-15"
    )
    df[AGE_COL] = (df[INSPECTION_YEAR_COL] - df[MAINTENANCE_YEAR_COL]) * 12
    df = df[df[AGE_COL] >= 0].reset_index(drop=True)

    wear = (
        df[AGE_COL] / 240
        + df["intensity_p50"] / 30_000
        + rng.normal(0, 0.25, len(df))
    )
    for kind in DAMAGE_KINDS:
        noisy = wear + rng.normal(0, 0.3, len(df))
        df[score_col(kind)] = np.clip(np.round(noisy * 2.2), 0, 3)
        df[class_col(kind)] = df[score_col(kind)].map(CLASS_BY_SCORE)
    df[SCORE_COL] = df[score_col("rafeling")]
    return df


def make_tables(
    n: int = 200, per_segment: int = 5, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    reference = make_reference(n, seed)
    return reference, make_inspections(reference, per_segment, seed)


if __name__ == "__main__":  # a demo that needs no data at all
    from roadwear.schema import validate_inspections, validate_reference

    reference, inspections = make_tables()
    print(validate_reference(reference).summary())
    print(validate_inspections(inspections).summary())
