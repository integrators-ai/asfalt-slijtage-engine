"""Build the four deliverables from a benchmark run.

    outputs/benchmark/<run>/pairs.parquet  ->  two figures, one layer, one table

    python scripts/build_report.py --run latest --price-per-m2 42.50

Reads the pair frame and nothing else, so every number here traces back to the
rows that produced it. The run's provenance sidecar is carried forward into the
report's own, including the sha256 of the pair frame it was built from.
"""

import argparse
from pathlib import Path

import pandas as pd

from roadwear.benchmark import report
from roadwear.benchmark.pairs import HEADLINE_BUCKET, validate_pairs
from roadwear.delivery import sha256, write_provenance


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--run", default="latest")
    p.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    p.add_argument("--horizon", default=HEADLINE_BUCKET,
                   help="horizon bucket for the headline figures (default 3-5 years)")
    p.add_argument("--reference-method", default="B2",
                   help="the CROW variant AsfaltAI is compared against")
    p.add_argument("--price-per-m2", type=float, default=None,
                   help="standaard m²-prijs deklaagvervanging; without it the "
                        "budget annotation reports the price as missing")
    p.add_argument("--briefing-colours", action="store_true",
                   help="use the briefing's green/red instead of the "
                        "colour-vision-safe diverging pair")
    p.add_argument("--bootstrap", type=int, default=1000)
    args = p.parse_args()

    run_dir = args.outputs_dir / "benchmark" / args.run
    pairs_path = run_dir / "pairs.parquet"
    if not pairs_path.exists():
        raise SystemExit(
            f"REFUSED: {pairs_path} not found. Run scripts/run_benchmark.py first."
        )

    pairs = pd.read_parquet(pairs_path)
    validate_pairs(pairs)
    out = run_dir / "report"
    out.mkdir(parents=True, exist_ok=True)

    print(f"Report for {args.run} — horizon {args.horizon}, reference {args.reference_method}\n")

    bars = report.method_bars(
        pairs, out / "1_trefkans_r2.png", horizon=args.horizon, n_boot=args.bootstrap
    )
    bars.to_csv(out / "1_trefkans_r2.csv", index=False, sep=";")
    print("1. method bars")
    for _, r in bars.iterrows():
        print(f"   {r['method']:<4} {r['metric']:<9} {100 * r['value']:6.1f}%  "
              f"[{100 * r['lo']:.1f}, {100 * r['hi']:.1f}]")

    # Ranking and interval metrics. Tabular, not a fifth visual — the briefing
    # allows exactly four. These are the ones the maintenance plan is built
    # from: trefkans and R2 both reward getting the LEVEL right on a
    # near-constant target, while these ask whether the right wegvakken come
    # first. c_index_within_cell is the sharpest of them: a method constant
    # inside a CROW cell scores exactly 0.5 there by construction, so anything
    # above it is per-wegvak signal and nothing else.
    summary = report.method_summary(pairs, horizon=args.horizon)
    summary.to_csv(out / "1b_reliability.csv", index=False, sep=";")
    print("\n1b. ranking & interval metrics")
    cols = [c for c in ("method", "c_index", "top_decile_trefkans",
                        "c_index_within_cell", "r2_within_mixture",
                        "dekking_interval", "dekking_gap_to_80")
            if c in summary.columns]
    print(summary[cols].round(3).to_string(index=False))

    layer, legend = report.map_layer(pairs, args.reference_method)
    layer.to_csv(out / "2_map_layer.csv", index=False, sep=";")
    legend.as_frame().to_csv(out / "2_map_legend.csv", index=False, sep=";")
    n_geo = report.map_geojson(layer, args.outputs_dir, out / "2_map_layer.geojson")
    print(f"\n2. map layer: {len(layer)} wegvakken, {n_geo} with geometry")
    print(f"   {layer['delta_class'].value_counts().to_dict()}")

    hist = report.delta_histogram(
        pairs, out / "3_delta_planjaar.png",
        reference_method=args.reference_method,
        price_per_m2=args.price_per_m2,
        briefing_colours=args.briefing_colours,
    )
    print("\n3. delta histogram")
    print(f"   uitstelruimte {hist['uitstelruimte_m2_jaar']:,.0f} m²·jaar · "
          f"mean Δ {hist['mean_delta']:+.2f} · mean |Δ| {hist['mean_abs_delta']:.2f}")
    print(f"   {hist['text']}")

    table = report.deklaagtype_table(pairs, horizon=args.horizon)
    table.to_csv(out / "4_per_deklaagtype.csv", index=False, sep=";")
    shown = table[~table["suppressed"]]
    print(f"\n4. per deklaagtype: {len(table)} rows, "
          f"{len(table) - len(shown)} suppressed (<30 wegvakken)")
    cols = [c for c in ("groep", "deklaagtype", "n_wegvakken", "m2",
                        "trefkans_AI", "trefkans_B2", "mean_abs_delta",
                        "pct_crow_geen_einde") if c in shown.columns]
    print(shown[cols].to_string(index=False))

    write_provenance(out / "report.json", {
        "run": args.run,
        "pairs": {"path": str(pairs_path), "sha256": sha256(pairs_path)},
        "horizon": args.horizon,
        "reference_method": args.reference_method,
        "price_per_m2": args.price_per_m2,
        "briefing_colours": args.briefing_colours,
        "bootstrap": args.bootstrap,
        "histogram": {k: v for k, v in hist.items() if k != "text"},
        "reliability": summary.set_index("method").to_dict(orient="index"),
        "colour_note": legend.note,
    })
    print(f"\n  -> {out}")


if __name__ == "__main__":
    main()
