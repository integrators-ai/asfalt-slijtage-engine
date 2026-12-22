"""Build a multi-kind features parquet: fits ``exp_decay`` per damage kind.

Usage:
    python scripts/build_features_multitask.py \\
        --damage-kinds rafeling,scheurvorming \\
        --output outputs/features_multitask.parquet

Mirrors ``build_curves_province.py`` but writes ``y_values_<kind>``
and ``p1_<kind>, p2_<kind>[, p3_<kind>]`` columns per damage kind in
``--damage-kinds``. The *first* kind in the list is the primary (drives the
monotone time-series split); the rest have NaN inspection values imputed to 0.

For the reference (inference) table use the existing ``build_features.py``
built by ``build_tables.py`` — the reference shape is identical across model
variants.
"""

import argparse
from pathlib import Path

from roadwear.clients import client_dir, shared_dir
from roadwear.clients.provincie_utrecht import (
    INTENSITY_SOURCES,
    SLUG,
    TIMESERIES_AUX_COLS,
    load_segments,
)
from roadwear.constants import DAMAGE_KIND_COLS, DAMAGE_MAPS
from roadwear.timeseries import (
    create_multitask_exponents_datasets,
    create_multitask_timeseries_datasets,
)

def _parse_kinds(value: str) -> tuple[str, ...]:
    kinds = tuple(k.strip() for k in value.split(",") if k.strip())
    unknown = [k for k in kinds if k not in DAMAGE_KIND_COLS]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"Unknown damage kinds: {unknown}. Known: {sorted(DAMAGE_KIND_COLS)}"
        )
    if len(kinds) < 2:
        raise argparse.ArgumentTypeError(
            f"--damage-kinds needs at least 2 kinds (got {kinds!r}); "
            f"use the single-task build_features.py for one."
        )
    return kinds


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--output", type=Path, required=True, help="parquet output path")
    p.add_argument(
        "--damage-kinds",
        type=_parse_kinds,
        required=True,
        help=f"comma-separated kinds; first is primary. Known: {sorted(DAMAGE_KIND_COLS)}",
    )
    p.add_argument(
        "--intensity-source",
        choices=INTENSITY_SOURCES,
        default="fileradar",
    )
    p.add_argument(
        "--intensity-method",
        choices=("auto", "sjoin", "interp"),
        default="auto",
    )
    args = p.parse_args()

    data_dir: Path = args.data_dir
    damage_kinds: tuple[str, ...] = args.damage_kinds
    print(f"Damage kinds: {list(damage_kinds)} (primary: {damage_kinds[0]})")

    matched, intensity_cols = load_segments(
        client_dir(data_dir, SLUG),
        shared_dir(data_dir),
        args.intensity_source,
        args.intensity_method,
    )

    aux_cols = {**TIMESERIES_AUX_COLS, **{c: float for c in intensity_cols}}
    ds = create_multitask_timeseries_datasets(
        matched,
        damage_kinds=damage_kinds,
        damage_kind_cols=DAMAGE_KIND_COLS,
        damage_maps=DAMAGE_MAPS,
        aux_cols=aux_cols,
    )
    ds = create_multitask_exponents_datasets(ds, damage_kinds=damage_kinds)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    ds.to_parquet(args.output, index=False)
    print(f"Wrote {len(ds)} multitask rows ({len(damage_kinds)} kinds) → {args.output}")


if __name__ == "__main__":
    main()
