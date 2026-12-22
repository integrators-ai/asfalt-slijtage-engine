"""Build one client's contract tables from its raw export.

    [national layers] -> [client adapter] -> reference.parquet + inspections.parquet

One command per client. Everything downstream — training, inference, delivery —
reads the two parquets this writes and never looks at a raw file again.

    python scripts/build_tables.py --client gemeente-utrecht
    python scripts/build_tables.py --client provincie-utrecht

Both tables are checked against ``roadwear.schema`` before anything is written,
so an adapter that forgets a column fails here, naming it, rather than three
steps later inside a fit. Each output gets a ``.provenance.json`` sidecar
recording the sha256 of every raw input, which closes the chain
raw -> reference -> model -> delivery.
"""

import argparse
from pathlib import Path

from roadwear.clients import (
    CLIENTS,
    check_raw_inputs,
    client_dir,
    load_client,
    outputs_dir,
    shared_dir,
)
from roadwear.delivery import sha256, write_provenance
from roadwear.schema import validate_inspections, validate_reference

REFERENCE_NAME = "reference.parquet"
INSPECTIONS_NAME = "inspections.parquet"


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--client", choices=sorted(CLIENTS), required=True)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    p.add_argument(
        "--intensity-source",
        default=None,
        help="national intensity source; defaults to the adapter's first accepted one",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="check the raw inputs are present and exit, running no joins",
    )
    args = p.parse_args()

    adapter = load_client(args.client)
    raw_dir = client_dir(args.data_dir, args.client)
    layers_dir = shared_dir(args.data_dir)
    out_dir = outputs_dir(args.outputs_dir, args.client)
    source = args.intensity_source or adapter.INTENSITY_SOURCES[0]

    print(f"{adapter.NAME} ({adapter.SLUG})")
    print(f"  raw      {raw_dir}")
    print(f"  layers   {layers_dir}")
    print(f"  outputs  {out_dir}")
    print(f"  intensity source: {source}")

    missing = check_raw_inputs(adapter, raw_dir)
    if not layers_dir.exists():
        missing.append(layers_dir)
    if missing:
        raise SystemExit(
            "REFUSED: missing inputs:\n"
            + "".join(f"  {m}\n" for m in missing)
            + "National layers belong in data/_shared/, client exports in "
            f"data/{args.client}/."
        )
    if args.dry_run:
        print("\ndry run; inputs are present, nothing built")
        return

    print()
    reference, inspections = adapter.build_tables(raw_dir, layers_dir, source)

    # Validate before writing: a refused build must not leave a half-valid
    # table on disk for the next step to pick up.
    ref_report = validate_reference(reference)
    insp_report = validate_inspections(inspections) if inspections is not None else None

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_hashes = {
        name: {"path": str(raw_dir / fn), "sha256": sha256(raw_dir / fn)}
        for name, fn in adapter.RAW.items()
        if (raw_dir / fn).exists()
    }

    print()
    for report, df, name in (
        (ref_report, reference, REFERENCE_NAME),
        (insp_report, inspections, INSPECTIONS_NAME),
    ):
        if report is None:
            print(f"{adapter.NAME} has no inspection history; inference-only.")
            continue
        path = out_dir / name
        df.to_parquet(path, index=False)
        write_provenance(path, {
            "client": adapter.SLUG,
            "table": report.table,
            "n_rows": report.n_rows,
            "intensity_source": source,
            "intensity_cols": list(report.intensity_cols),
            "damage_kinds": list(report.damage_kinds),
            "null_counts": report.null_counts,
            "raw_inputs": raw_hashes,
        })
        print(report.summary())
        print(f"  -> {path}\n")


if __name__ == "__main__":
    main()
