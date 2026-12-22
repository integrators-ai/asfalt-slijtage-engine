"""Publish one client's built artefacts to a dashboard.

    python scripts/publish.py --client gemeente-utrecht --to http://localhost:8000
    python scripts/publish.py --client gemeente-utrecht --to ... --kind predictions

Pushes whatever is on disk under ``outputs/<client>/``, each file with its own
``.provenance.json`` as the manifest, so the dashboard can check the sha256 and
can answer where any number on screen came from. Nothing is computed here —
build the artefacts first:

    scripts/build_tables.py       -> reference.parquet, inspections.parquet
    scripts/export_predictions.py -> predictions_<kind>.parquet
    scripts/run_benchmark.py      -> benchmark/<run>/pairs.parquet

Two manifests carry something that is not in a sidecar, because it is the
client module's knowledge rather than the build's:

* **``design_life_years``** — the theoretical deklaag life per IMBOR
  verhardingstype. The dashboard prices replacement against it and the gemeente
  export's own column is empty (0 of 3346 rows), so it has to come from here.
* **``layers``** — which vintage of the shared national layers the macro
  factors were joined from. One client's export going stale is that client's
  problem; a shared layer changing makes *every* client's tables stale, and
  without this the dashboard cannot tell the two apart.

The operator key is this repo's side of the pipeline, not a login: the
dashboard's own tenants can read their data but never write it.
"""

import argparse
import os
import tempfile
from pathlib import Path

import pandas as pd

from roadwear import publish
from roadwear.clients import CLIENTS, load_client, outputs_dir, shared_dir
from roadwear.delivery import sha256
from roadwear.layers import shared_fingerprint

DEFAULT_BENCHMARK = Path("outputs/benchmark/latest/pairs.parquet")
SOURCE_COL = "bron"


def _artefacts(out_dir: Path, kinds: set[str], benchmark: Path) -> list[tuple[str, Path]]:
    """(kind, path) for everything present on disk that was asked for."""
    found: list[tuple[str, Path]] = []
    if "segments" in kinds and (p := out_dir / "reference.parquet").exists():
        found.append(("segments", p))
    if "inspections" in kinds and (p := out_dir / "inspections.parquet").exists():
        found.append(("inspections", p))
    if "predictions" in kinds:
        found += [("predictions", p) for p in sorted(out_dir.glob("predictions_*.parquet"))]
    if "benchmark" in kinds and benchmark.exists():
        found.append(("benchmark", benchmark))
    return found


def _slice_benchmark(pairs_path: Path, source_id: str, tmp: Path) -> tuple[Path, dict]:
    """This client's rows of a cross-source pair frame, plus a manifest.

    The pair frame is one file covering every client by design — the whole
    point is that the same (wegvak, toetsinspectie) pairs are put to every
    method, and the client is only a breakdown column. The dashboard is
    per-tenant, so the rows are split here rather than giving its tenancy check
    a special case for one table. The manifest names the parent file and its
    sha256, so the slice is traceable back to the frame every published number
    was derived from.
    """
    pairs = pd.read_parquet(pairs_path)
    mine = pairs[pairs[SOURCE_COL] == source_id]
    if mine.empty:
        raise SystemExit(
            f"{pairs_path} has no rows with {SOURCE_COL} == {source_id!r}. "
            f"Present: {', '.join(sorted(pairs[SOURCE_COL].unique()))}."
        )
    out = tmp / f"pairs_{source_id}.parquet"
    mine.to_parquet(out, index=False)

    manifest = publish.read_manifest(pairs_path)
    manifest["sha256"] = sha256(out)
    manifest["filename"] = out.name
    manifest["derived_from"] = {
        "path": str(pairs_path),
        "sha256": publish.read_manifest(pairs_path)["sha256"],
        "filter": f"{SOURCE_COL} == {source_id!r}",
        "n_rows_parent": int(len(pairs)),
    }
    return out, manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--client", required=True, choices=sorted(CLIENTS))
    p.add_argument("--to", required=True, help="dashboard base URL, e.g. http://localhost:8000")
    p.add_argument("--kind", action="append", choices=publish.KINDS, default=None,
                   help="repeatable; default is every kind found on disk")
    p.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    p.add_argument("--operator-key", default=os.environ.get("ASPHALT_OPERATOR_KEY", ""),
                   help="default: $ASPHALT_OPERATOR_KEY")
    p.add_argument("--skip-unchanged", action="store_true",
                   help="skip an artefact whose sha256 the registry already holds")
    p.add_argument("--dry-run", action="store_true",
                   help="print what would be pushed, send nothing")
    args = p.parse_args()

    if not args.operator_key and not args.dry_run:
        raise SystemExit("No operator key. Pass --operator-key or set $ASPHALT_OPERATOR_KEY.")

    client = load_client(args.client)
    out_dir = outputs_dir(args.outputs_root, args.client)
    kinds = set(args.kind or publish.KINDS)
    found = _artefacts(out_dir, kinds, args.benchmark)
    if not found:
        raise SystemExit(
            f"Nothing to publish for {args.client} under {out_dir}. "
            "Build the tables first: scripts/build_tables.py --client " + args.client
        )

    remote = {}
    if args.skip_unchanged and not args.dry_run:
        remote = publish.remote_versions(args.to, args.operator_key, args.client)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for kind, path in found:
            if kind == "benchmark":
                path, manifest = _slice_benchmark(path, args.client, tmp)
            else:
                manifest = publish.read_manifest(path)
            manifest["source_id"] = args.client
            manifest["name"] = client.NAME

            if kind == "segments":
                manifest["design_life_years"] = dict(client.DESIGN_LIFE_YEARS)
                intensity = manifest["provenance"].get("intensity_source", "fileradar")
                manifest["layers"] = shared_fingerprint(
                    shared_dir(args.data_root), intensity
                )

            size_mb = path.stat().st_size / 1e6
            if (
                args.skip_unchanged
                and remote.get((kind, path.name)) == manifest["sha256"]
            ):
                print(f"  = {kind:<12} {path.name} unchanged, skipped")
                continue
            if args.dry_run:
                print(f"  > {kind:<12} {path.name} ({size_mb:.1f} MB) "
                      f"sha {manifest['sha256'][:12]}")
                continue

            result = publish.push(
                args.to, args.operator_key, args.client, kind, path, manifest
            )
            detail = ", ".join(f"{k}={v}" for k, v in result.items() if k != "id")
            print(f"  + {kind:<12} {path.name} ({size_mb:.1f} MB) -> {detail}")

    print(f"{'Would publish' if args.dry_run else 'Published'} "
          f"{len(found)} artefact(s) for {args.client} to {args.to}")


if __name__ == "__main__":
    main()
