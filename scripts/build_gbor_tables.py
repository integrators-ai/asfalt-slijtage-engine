"""Re-anchor and scope the province contract tables onto a GBOR asset export.

    reference.parquet + inspections.parquet + <GBOR>.xlsx
        -> reference.parquet + inspections.parquet   (same contract, new vintage)

The GBOR export is the province's asset register. It carries no geometry and no
damage observation, so it cannot build a reference table of its own — the
national-layer joins have nowhere to land. What it does carry is a *newer*
``Jaar laatste onderhoud`` than the inspection export the contract tables were
built from (measured: up to 2025, against 2023), and the asset list the client
actually wants forecast.

So it is an overlay, not a source: the macro factors, the geometry and the
damage history stay as ``build_tables.py`` produced them, and this script
changes two things.

* **The anchor.** ``x = 0`` moves to the GBOR year. That is the whole point —
  a segment resurfaced in 2025 is a new surface, and every age on it is wrong
  until the anchor moves.
* **The scope.** Only wegvakken in the GBOR export survive. A forecast over
  assets the client no longer lists is not the run they asked for.

Moving the anchor forward invalidates inspections behind it: they describe a
surface that has since been replaced. They are dropped here, by the same rule
``schema.validate_inspections`` enforces, which is why some segments come out
with no history left and are forecast uncalibrated.

    python scripts/build_gbor_tables.py --client provincie-utrecht \\
        --outputs-root outputs-gbor2026

The GBOR key is ``Wegvakonderdeel``, not a BGT guid; the mapping between them
only exists in the client's inspection export, so that file is read for its two
id columns and nothing else.
"""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from roadwear.clients import CLIENTS, client_dir, load_client, outputs_dir
from roadwear.delivery import sha256, write_provenance
from roadwear.layers._util import load_damage_data
from roadwear.schema import (
    AGE_COL,
    ID_COL,
    INSPECTION_YEAR_COL,
    MAINTENANCE_SOURCE_COL,
    MAINTENANCE_YEAR_COL,
    validate_inspections,
    validate_reference,
)

GBOR_ID = "Wegvakonderdeel"
GBOR_MAINTENANCE = "Jaar laatste onderhoud"
GBOR_CONSTRUCTION = "Jaar van aanleg"

# Raw-export column holding the GBOR id, and the guid it was matched onto.
RAW_ID = "wegvakonderdeel"

# 0 is "not recorded" in both year columns. 1900 is this register's other
# unknown sentinel — see the gemeente note in the README; every real year in
# either column sits well above it. Anything past the current year is a typo
# (measured: one row at 4042).
UNKNOWN_YEARS = (0, 1900)


def gbor_years(gbor: pd.DataFrame, max_year: int) -> pd.DataFrame:
    """``(year, source)`` per GBOR row: last maintenance, else construction.

    A never-maintained segment has only its construction year, and for the
    curve's x=0 — "last time this surface was new" — that is what aanleg means.
    The two are kept apart in ``maintenance_year_source`` because the benchmark
    panel decides on it which anchors it is willing to trust.
    """
    def clean(col: str) -> pd.Series:
        y = pd.to_numeric(gbor[col], errors="coerce").replace(list(UNKNOWN_YEARS), np.nan)
        return y.where(y <= max_year)

    maintenance, construction = clean(GBOR_MAINTENANCE), clean(GBOR_CONSTRUCTION)
    return pd.DataFrame({
        "gbor_year": maintenance.fillna(construction),
        "gbor_source": np.where(
            maintenance.notna(), "maintenance",
            np.where(construction.notna(), "construction", None),
        ),
    })


def anchors(gbor: pd.DataFrame, raw_inspections: pd.DataFrame, max_year: int) -> pd.DataFrame:
    """One row per BGT guid: the GBOR anchor year and where it came from.

    Several GBOR wegvakonderdelen can match one BGT polygon, and 13 of 3 339
    disagree about the year (spread 4-19 yr). The latest wins: it is the most
    recent work recorded on that surface, and anchoring on the older one would
    claim an age the register contradicts.
    """
    ids = (
        raw_inspections[[RAW_ID, ID_COL]]
        .dropna()
        .drop_duplicates(subset=[RAW_ID])
    )
    joined = (
        gbor.rename(columns={GBOR_ID: RAW_ID})
        .join(gbor_years(gbor, max_year))
        .merge(ids, on=RAW_ID, how="left")
        .dropna(subset=[ID_COL, "gbor_year"])
    )
    latest = joined.sort_values("gbor_year").drop_duplicates(subset=[ID_COL], keep="last")
    return latest[[ID_COL, "gbor_year", "gbor_source"]].reset_index(drop=True)


def reanchor(df: pd.DataFrame, anchor: pd.DataFrame) -> pd.DataFrame:
    """Scope ``df`` to the anchored guids and move its maintenance year onto them."""
    out = df.merge(anchor, on=ID_COL, how="inner")
    out[MAINTENANCE_YEAR_COL] = out["gbor_year"].astype(float)
    out[MAINTENANCE_SOURCE_COL] = out["gbor_source"]
    return out.drop(columns=["gbor_year", "gbor_source"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--client", default="provincie-utrecht", choices=sorted(CLIENTS))
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--source-root", type=Path, default=Path("outputs"),
                   help="where the tables to re-anchor live")
    p.add_argument("--outputs-root", type=Path, required=True,
                   help="where the re-anchored tables go; must differ from --source-root")
    p.add_argument("--sheet", default="GBOR")
    p.add_argument("--max-year", type=int, default=datetime.now().year)
    args = p.parse_args()

    if args.outputs_root.resolve() == args.source_root.resolve():
        raise SystemExit(
            "REFUSED: --outputs-root is --source-root. The re-anchored tables are "
            "a different vintage over a smaller scope; writing them over the "
            "originals would silently re-point every other run at them."
        )

    client = load_client(args.client)
    raw_dir = client_dir(args.data_dir, args.client)
    gbor_path = raw_dir / client.RAW["gbor"]
    inspections_raw = raw_dir / client.RAW["inspections"]
    src = outputs_dir(args.source_root, args.client)
    dst = outputs_dir(args.outputs_root, args.client)

    missing = [q for q in (gbor_path, inspections_raw,
                           src / "reference.parquet", src / "inspections.parquet")
               if not q.exists()]
    if missing:
        raise SystemExit("Missing input(s):\n  " + "\n  ".join(str(q) for q in missing))

    gbor = pd.read_excel(gbor_path, sheet_name=args.sheet)
    anchor = anchors(gbor, load_damage_data(inspections_raw), args.max_year)
    print(f"{len(gbor)} GBOR rows -> {len(anchor)} BGT guids with a usable anchor")
    print("  " + ", ".join(f"{k}: {v}" for k, v in
                           anchor["gbor_source"].value_counts().items()))

    reference = pd.read_parquet(src / "reference.parquet")
    inspections = pd.read_parquet(src / "inspections.parquet")

    new_reference = reanchor(reference, anchor)
    moved = int((
        new_reference.merge(reference[[ID_COL, MAINTENANCE_YEAR_COL]],
                            on=ID_COL, suffixes=("", "_old"))
        .eval(f"{MAINTENANCE_YEAR_COL} != {MAINTENANCE_YEAR_COL}_old")
    ).sum())
    print(f"reference: {len(reference)} -> {len(new_reference)} segments "
          f"({moved} anchors moved)")

    new_inspections = reanchor(inspections, anchor)
    new_inspections[AGE_COL] = (
        new_inspections[INSPECTION_YEAR_COL] - new_inspections[MAINTENANCE_YEAR_COL]
    ) * 12
    before = len(new_inspections)
    new_inspections = new_inspections[new_inspections[AGE_COL] >= 0]
    print(f"inspections: {len(inspections)} -> {before} in scope -> "
          f"{len(new_inspections)} after the new anchor "
          f"({new_inspections[ID_COL].nunique()} segments keep a history)")

    reports = [validate_reference(new_reference), validate_inspections(new_inspections)]
    for r in reports:
        print(r.summary())

    dst.mkdir(parents=True, exist_ok=True)
    for name, frame, report in (("reference.parquet", new_reference, reports[0]),
                                ("inspections.parquet", new_inspections, reports[1])):
        path = dst / name
        frame.to_parquet(path, index=False)
        write_provenance(path, {
            "client": args.client,
            "name": client.NAME,
            "kind": report.table,
            "derived_from": {
                "path": str(src / name),
                "sha256": sha256(src / name),
            },
            "gbor": {
                "path": str(gbor_path),
                "sha256": sha256(gbor_path),
                "sheet": args.sheet,
                "n_rows": len(gbor),
                "n_anchors": len(anchor),
                "anchor_sources": anchor["gbor_source"].value_counts().to_dict(),
                "max_year": args.max_year,
            },
            "n_rows": report.n_rows,
            "intensity_cols": list(report.intensity_cols),
            "anchors_moved": moved,
        })
        print(f"  -> {path}")


if __name__ == "__main__":
    main()
