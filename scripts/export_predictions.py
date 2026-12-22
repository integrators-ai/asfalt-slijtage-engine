"""Trained curve bundle + contract tables -> predictions.parquet for the dashboard.

    python scripts/export_predictions.py --client gemeente-utrecht \\
        --damage-kind rafeling \\
        --model models/gemeente-utrecht/curve_model_rafeling_reanchored.joblib

One row per wegvak with its whole curve sampled densely, so the dashboard plots
a forecast without knowing anything about the model. This is the only place a
``.joblib`` is opened on the way to the dashboard: the dashboard stores what
comes out of here and never loads a model itself.

``--reanchor/--no-reanchor`` must match how the bundle was trained. The gemeente
curve bundles are the ``_reanchored`` ones; getting it wrong silently cuts the
inspection history differently than the training table was cut, which moves
every age and every forecast with it.
"""

import argparse
from pathlib import Path

import pandas as pd

from roadwear.clients import CLIENTS, load_client, outputs_dir
from roadwear.constants import DEFAULT_AS_OF_YEAR
from roadwear.delivery import sha256, write_provenance
from roadwear.forecast import forecast
from roadwear.training import ModelBundle


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--client", required=True, choices=sorted(CLIENTS))
    p.add_argument("--damage-kind", required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--as-of", type=int, default=DEFAULT_AS_OF_YEAR)
    p.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    p.add_argument("--output", type=Path, default=None,
                   help="default: outputs/<client>/predictions_<damage-kind>.parquet")
    p.add_argument("--no-reanchor", dest="reanchor", action="store_false",
                   help="anchor every sub-series on the recorded maintenance year. "
                        "Must match how the bundle was trained.")
    args = p.parse_args()

    client = load_client(args.client)
    out_dir = outputs_dir(args.outputs_root, args.client)
    reference_path = out_dir / "reference.parquet"
    inspections_path = out_dir / "inspections.parquet"
    output = args.output or out_dir / f"predictions_{args.damage_kind}.parquet"

    missing = [p for p in (reference_path, args.model) if not p.exists()]
    if missing:
        raise SystemExit(
            "Missing input(s):\n  " + "\n  ".join(str(p) for p in missing)
            + f"\nBuild the tables with: scripts/build_tables.py --client {args.client}"
        )

    bundle = ModelBundle.load(args.model)
    reference = pd.read_parquet(reference_path)
    inspections = (
        pd.read_parquet(inspections_path) if inspections_path.exists() else None
    )
    if inspections is None:
        print(f"No {inspections_path.name}: anchoring on recorded maintenance years "
              "only, nothing levelled.")

    preds, meta = forecast(
        bundle, reference, inspections, args.damage_kind, args.as_of,
        reanchor=args.reanchor,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(output, index=False)

    write_provenance(output, {
        "client": args.client,
        "name": client.NAME,
        "kind": "predictions",
        "model": {
            "path": str(args.model),
            "sha256": sha256(args.model),
            "name": args.model.stem,
            **{k: meta[k] for k in ("regressor", "keep_flat")},
        },
        "reference": {"path": str(reference_path), "sha256": sha256(reference_path)},
        "inspections": (
            {"path": str(inspections_path), "sha256": sha256(inspections_path)}
            if inspections is not None else None
        ),
        "forecast": meta,
    })

    calibrated = meta["n_calibrated"]
    print(f"Wrote {len(preds)} segments -> {output}")
    print(f"  with an inspection run : {meta['n_with_series']}")
    print(f"  re-anchored on a drop  : {meta['n_reanchored']}")
    print(f"  calibrated on a reading: {calibrated}"
          + (f" (median p3 {meta['median_p3_months'] / 12:+.1f} yr)" if calibrated else ""))
    for h in ("now", "1y", "2y", "5y", "10y"):
        print(f"  mean score {h:>3}: {preds[f'score_{h}'].mean():.3f}")


if __name__ == "__main__":
    main()
