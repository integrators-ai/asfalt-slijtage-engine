"""Build the province curve-training table: one row per segment-series with p1/p2.

Research track. The inference-shaped reference table comes from
``build_tables.py --client provincie-utrecht``, which is also what the
production path reads — this script only makes the curve fit.

Usage:
    python scripts/build_curves_province.py --output outputs/provincie-utrecht/curves_2p.parquet

Pass ``--intensity-source legacy`` to fall back to the older
``Intensiteiten_beide_richtingen_weekdag.json`` source; the default is the
Fileradar AI intensity GeoJSON. A model trained on one source cannot be applied
to a reference built from the other.

``--from-tables <root>`` reads ``<root>/provincie-utrecht/inspections.parquet``
instead of the raw export. Same curves, two reasons to want it: it skips the
8 GB BGT read, and — the reason it exists — it is the only way a table built by
something *other* than this client's raw export reaches training. The GBOR
re-anchored tables are one, and a bundle trained off the raw path would carry
the old anchors while the forecast carries the new ones.
"""

import argparse
from pathlib import Path

import pandas as pd

from roadwear.clients import client_dir, outputs_dir, shared_dir
from roadwear.clients.provincie_utrecht import (
    INTENSITY_SOURCES,
    SLUG,
    TIMESERIES_AUX_COLS,
    load_segments,
)
from roadwear.constants import rafeling_map, scheurvorming_map
from roadwear.features import detect_intensity_cols
from roadwear.schema import INSPECTION_DATE_COL, score_col
from roadwear.timeseries import create_exponents_datasets, create_timeseries_datasets

DAMAGE_KIND_MAPS = {"rafeling": rafeling_map, "scheurvorming": scheurvorming_map}
DAMAGE_KIND_COLS = {"rafeling": "a-rafeling.1", "scheurvorming": "a-scheurvorming.1"}

# The contract's score column is already on the 0-3 scale the raw severity
# strings are mapped onto, so the map is the identity. It is still passed
# rather than skipped: create_timeseries_datasets drops whatever the map does
# not cover, which is what rejects a stray out-of-scale value.
IDENTITY_SCORE_MAP = {float(v): v for v in range(4)}

# TIMESERIES_AUX_COLS names two columns the raw frame has and the contract
# table does not. Neither is a model input: bgt_source records which BGT file a
# row matched, and the geometry is carried on the reference table instead.
TABLE_AUX_SKIP = ("bgt_source", "geometry")

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--output", type=Path, required=True, help="parquet output path")
    p.add_argument(
        "--damage-kind",
        choices=tuple(DAMAGE_KIND_MAPS),
        default="rafeling",
    )
    p.add_argument(
        "--intensity-source",
        choices=INTENSITY_SOURCES,
        default="fileradar",
        help="Which intensity dataset to use (default: fileradar).",
    )
    p.add_argument(
        "--intensity-method",
        choices=("auto", "sjoin", "interp"),
        default="auto",
        help="Join method: 'auto' picks per-source default (sjoin for fileradar, interp for legacy).",
    )
    p.add_argument(
        "--from-tables",
        type=Path,
        default=None,
        metavar="ROOT",
        help="read ROOT/<client>/inspections.parquet instead of the raw export",
    )
    p.add_argument(
        "--reanchor-splits",
        action="store_true",
        help="anchor each post-drop sub-series on its inferred maintenance date "
             "rather than the segment's recorded one. Off by default: it changes "
             "the training table, and the published province metrics were "
             "produced without it.",
    )
    args = p.parse_args()

    data_dir: Path = args.data_dir
    if args.from_tables is not None:
        path = outputs_dir(args.from_tables, SLUG) / "inspections.parquet"
        if not path.exists():
            raise SystemExit(f"Missing input: {path}")
        matched = pd.read_parquet(path)
        intensity_cols = detect_intensity_cols(matched)
        damage_col, damage_map = score_col(args.damage_kind), IDENTITY_SCORE_MAP
        date_col = INSPECTION_DATE_COL
        aux = {c: t for c, t in TIMESERIES_AUX_COLS.items() if c not in TABLE_AUX_SKIP}
        print(f"Loaded {len(matched)} inspections from {path}")
    else:
        matched, intensity_cols = load_segments(
            client_dir(data_dir, SLUG),
            shared_dir(data_dir),
            args.intensity_source,
            args.intensity_method,
        )
        damage_col, damage_map = DAMAGE_KIND_COLS[args.damage_kind], DAMAGE_KIND_MAPS[args.damage_kind]
        date_col = "datum_inspectie"
        aux = dict(TIMESERIES_AUX_COLS)

    args.output.parent.mkdir(parents=True, exist_ok=True)

    aux_cols = {**aux, **{c: float for c in intensity_cols}}
    ds = create_timeseries_datasets(
        matched,
        damage_col,
        map_dict=damage_map,
        date_col=date_col,
        aux_cols=aux_cols,
        reanchor_splits=args.reanchor_splits,
    )
    ds = create_exponents_datasets(ds)
    ds.to_parquet(args.output, index=False)
    print(f"Wrote {len(ds)} training rows → {args.output}")


if __name__ == "__main__":
    main()
