"""The production run: the one command that makes the delivered product.

Everything else in scripts/ is a research track. This is the path whose output
goes to a client, so it is deliberately narrow:

    reference table  ->  direct score model  ->  guarded delivery GeoJSON

It uses the score model, not the p1/p2 curve. Measured against the 17 711
gemeente inspections (mean rafeling damage 0.40 on 0-3), the score model's
one-year forecast means 0.27 — the right order of magnitude. The curve model
as shipped in October meant 1.80, 4.5x the observed record, because it was
trained with keep_flat=False on only the degrading segments. A curve model
retrained with --keep-flat-curves reaches 0.80, which passes the calibration
gate but only at 1.995x against a 2.0x limit. Until that gap closes, the curve
stays a research track and the score model is the product.

Usage:
    python scripts/run_production.py --client gemeente-utrecht --damage-kind rafeling
    python scripts/run_production.py --client gemeente-utrecht --damage-kind scheurvorming

Each run writes <output>.provenance.json recording the model hash, the
reference hash, the as-of year and the calibration verdict, so a delivered
file can always be traced back to what produced it.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from roadwear.clients import CLIENTS, load_client, models_dir, outputs_dir
from roadwear.constants import DEFAULT_AS_OF_YEAR

DAMAGE_KINDS = ("rafeling", "scheurvorming")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--client", choices=sorted(CLIENTS), required=True)
    p.add_argument("--damage-kind", choices=DAMAGE_KINDS, required=True)
    p.add_argument("--as-of", type=int, default=DEFAULT_AS_OF_YEAR)
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    p.add_argument("--output", type=Path,
                   help="defaults to <outputs-dir>/<client>/delivery_<kind>.geojson")
    p.add_argument("--dry-run", action="store_true",
                   help="print the delivery command and the input checks, run nothing")
    args = p.parse_args()

    adapter = load_client(args.client)
    kind = args.damage_kind
    out_dir = outputs_dir(args.outputs_dir, args.client)

    model = models_dir(args.models_dir, args.client) / f"score_model_{kind}.joblib"
    reference = out_dir / "reference.parquet"
    observed = out_dir / "inspections.parquet"
    output = args.output or out_dir / f"delivery_{kind}.geojson"

    missing = [p for p in (model, reference, observed) if not p.exists()]
    if missing:
        raise SystemExit(
            "REFUSED: missing production inputs:\n"
            + "".join(f"  {p}\n" for p in missing)
            + f"Build them with:\n"
            f"  python scripts/build_tables.py --client {args.client}\n"
            f"  python scripts/train_score.py {observed} --from-observations "
            f"--label-col score_{kind} --damage-kind {kind} "
            f"--output {model}\n"
            "See the README."
        )

    cmd = [
        sys.executable, str(Path(__file__).with_name("deliver_geojson.py")),
        str(model), str(reference),
        "--client", args.client,
        "--as-of", str(args.as_of),
        "--observed", str(observed),
        "--damage-kind", kind,
        "--output", str(output),
    ]
    # No --allow-uncalibrated: the production path never overrides its own gate.
    # A run that fails calibration is a run that must not ship.

    print(f"Production run — {adapter.NAME}, {kind}, as of {args.as_of}")
    for label, path in (("model", model), ("reference", reference), ("observed", observed)):
        print(f"  {label:<10} {path}")
    print(f"  {'output':<10} {output}")
    print()
    if args.dry_run:
        print("dry run; would execute:\n  " + " ".join(cmd))
        return

    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
