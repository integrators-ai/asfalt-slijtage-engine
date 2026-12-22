"""Run the AsfaltAI-versus-CROW benchmark and write the pair frame.

    contract tables -> panel -> every available method -> pairs.parquet

The pair frame is the deliverable of this script. Metrics and the report read
it and nothing else, so a published number can always be traced back to the
rows it came from.

    python scripts/run_benchmark.py --clients gemeente-utrecht --damage-kind rafeling

Fairness is structural, not a convention: one panel per source fixes the
(wegvak, toetsinspectie) pairs, every method is asked about those same pairs,
and ``validate_pairs`` refuses to write a frame where the methods disagree
about which pairs they covered.

Both AsfaltAI variants (AI, AI0) are re-fitted per fold, on the training folds
only, so neither ever sees a tested wegvak's later inspections. The other
methods carry no fitted state except the starred variants, which estimate
their lambda on the same folds.
"""

import argparse
import importlib
from pathlib import Path

import numpy as np
import pandas as pd

from roadwear.benchmark import mapping, pairs as P
from roadwear.benchmark.methods import REGISTRY, available_methods
from roadwear.benchmark.panel import (
    T0_AGE_YEARS,
    T0_DATE,
    build_panel,
    scope_table,
)
from roadwear.clients import CLIENTS, outputs_dir
from roadwear.delivery import sha256, write_provenance
from roadwear.schema import INSPECTION_DATE_COL, score_col, class_col

# Importing a method module is what registers it.
METHOD_MODULES = (
    "roadwear.benchmark.methods.naive",
    "roadwear.benchmark.methods.design_life",
    "roadwear.benchmark.methods.crow_curve",
    "roadwear.benchmark.methods.crow_matrix",
    "roadwear.benchmark.methods.asfalt_ai",
)


def load_methods() -> dict:
    """Register every method that imports cleanly.

    A method whose module is missing or broken is skipped with a warning
    rather than taking the run down: B3 in particular is expected to be
    unavailable, because CROW holds the copyright on its tables.
    """
    for module in METHOD_MODULES:
        try:
            importlib.import_module(module)
        except Exception as exc:  # noqa: BLE001 - a broken method is not fatal
            print(f"  WARNING: {module} did not load ({exc.__class__.__name__}: {exc})")
    usable = available_methods()
    for code, m in REGISTRY.items():
        if code not in usable:
            print(f"  {code} registered but unavailable: {m.name}")
    return usable


def _hit_time(
    method, segments: pd.DataFrame, base_age: np.ndarray, target: np.ndarray,
    max_years: int = 60,
) -> np.ndarray:
    """First age offset at which the method's curve reaches ``target``.

    This is the ``t*`` the briefing's trefkans is defined on: the hit is
    |t* - d| < 3 months, so what is needed is *when* the curve says the
    observed score occurs, not what score it predicts at the test date.
    """
    n = len(segments)
    found = np.full(n, np.nan)
    for step in range(max_years + 1):
        s = method.scores(segments, base_age + step)
        if s is None:
            return found
        found[np.isnan(found) & (np.asarray(s) >= target)] = step
        if not np.isnan(found).any():
            break
    return found


def rows_for_method(panel, method, damage_kind: str, source: str) -> pd.DataFrame:
    """One pair-frame block: this method, every (wegvak, toetsinspectie)."""
    seg = panel.segments.set_index(P.SEGMENT_COL)
    tests = panel.tests
    aligned = seg.loc[tests[P.SEGMENT_COL]].reset_index()

    observed = tests[score_col(damage_kind)].to_numpy(dtype=float)
    age_at_test = aligned[T0_AGE_YEARS].to_numpy(dtype=float) + tests["horizon_years"].to_numpy()

    predicted = method.scores(aligned, age_at_test) if method.supports_scores else None
    hit_time = (
        _hit_time(method, aligned, aligned[T0_AGE_YEARS].to_numpy(dtype=float), observed)
        if method.supports_scores
        else np.full(len(tests), np.nan)
    )

    plan = method.planyear(seg.reset_index())
    plan_by_segment = pd.DataFrame(
        {
            P.SEGMENT_COL: seg.index,
            P.PLANYEAR_COL: plan.year,
            P.PLANYEAR_LO_COL: plan.lo if plan.lo is not None else np.nan,
            P.PLANYEAR_HI_COL: plan.hi if plan.hi is not None else np.nan,
            P.NO_END_COL: plan.no_end if plan.no_end is not None else False,
        }
    ).set_index(P.SEGMENT_COL)
    per_test = plan_by_segment.loc[tests[P.SEGMENT_COL]].reset_index(drop=True)

    out = pd.DataFrame({
        P.SEGMENT_COL: tests[P.SEGMENT_COL].to_numpy(),
        P.SOURCE_COL: source,
        P.METHOD_COL: method.code,
        P.DEKLAAGTYPE_COL: aligned[P.DEKLAAGTYPE_COL].to_numpy(),
        P.DEKLAAG_GROUP_COL: aligned[P.DEKLAAG_GROUP_COL].to_numpy(),
        P.WEGTYPE_GROUP_COL: aligned[P.WEGTYPE_GROUP_COL].to_numpy(),
        P.ROAD_COL: aligned[P.ROAD_COL].to_numpy(),
        P.FOLD_COL: aligned[P.FOLD_COL].to_numpy(),
        P.AREA_COL: aligned[P.AREA_COL].to_numpy(),
        P.T0_YEAR_COL: aligned[T0_DATE].dt.year.to_numpy(),
        P.TEST_YEAR_COL: tests[INSPECTION_DATE_COL].dt.year.to_numpy(),
        P.TEST_DATE_COL: tests[INSPECTION_DATE_COL].to_numpy(),
        P.AGE_AT_T0_COL: aligned[T0_AGE_YEARS].to_numpy(dtype=float),
        P.HORIZON_COL: tests["horizon_years"].to_numpy(),
        P.HORIZON_BUCKET_COL: tests["horizon_bucket"].to_numpy(),
        P.OBSERVED_SCORE_COL: observed,
        P.OBSERVED_CLASS_COL: tests.get(class_col(damage_kind), pd.Series(index=tests.index)).to_numpy(),
        P.PREDICTED_SCORE_COL: predicted if predicted is not None else np.nan,
        P.HIT_TIME_COL: hit_time,
    })
    for col in (P.PLANYEAR_COL, P.PLANYEAR_LO_COL, P.PLANYEAR_HI_COL, P.NO_END_COL):
        out[col] = per_test[col].to_numpy()
    # Right-censored: the guideline was never observed to be exceeded.
    out[P.CENSORED_COL] = (
        panel.tests.groupby(P.SEGMENT_COL)[score_col(damage_kind)]
        .transform("max")
        .lt(2.0)
        .to_numpy()
    )
    return out


def run_source(
    panel, methods: dict, damage_kind: str, source: str, train_panel=None
) -> pd.DataFrame:
    """Score every method on ``panel``'s pairs.

    ``train_panel`` lets the fitted methods learn from a WIDER population than
    they are scored on — the train-full / test-decay-only comparison. Both
    panels share one fold assignment, so a wegvak tested in fold k is still
    absent from the folds its model was fitted on.

    Without it the two effects are confounded: restricting the panel makes the
    test set harder (which hits every method) AND shrinks the training set
    (which hits only the methods that have one). B2 has no training set, so an
    unseparated comparison flatters it.
    """
    train_panel = train_panel or panel
    blocks = []
    for code, method in methods.items():
        # AI and AI0 both learn from the training folds — they fit the
        # same forest and differ only in how its curve is anchored — and
        # so do the starred CROW variants.
        needs_fit = code.startswith("AI") or code.endswith("*")
        if not needs_fit:
            method.fit(panel, panel.segments)
            blocks.append(rows_for_method(panel, method, damage_kind, source))
            print(f"  {code}: {len(blocks[-1])} rows")
            continue

        # Cross-validated: train on four folds, answer for the fifth.
        per_fold = []
        for fold in sorted(panel.segments[P.FOLD_COL].unique()):
            train = train_panel.segments[train_panel.segments[P.FOLD_COL] != fold]
            held = panel.segments[panel.segments[P.FOLD_COL] == fold]
            if held.empty or train.empty:
                continue
            method.fit(train_panel, train)
            per_fold.append(
                rows_for_method(_subset_panel(panel, held), method, damage_kind, source)
            )
        blocks.append(pd.concat(per_fold, ignore_index=True))
        trained_on = "full panel" if train_panel is not panel else "same panel"
        print(f"  {code}: {len(blocks[-1])} rows ({panel.n_folds}-fold, "
              f"grouped by road, trained on {trained_on})")
    return pd.concat(blocks, ignore_index=True)


def _subset_panel(panel, segments: pd.DataFrame):
    """A panel restricted to one fold's wegvakken, for held-out prediction."""
    ids = set(segments[P.SEGMENT_COL])
    return type(panel)(
        source=panel.source,
        damage_kind=panel.damage_kind,
        segments=segments.reset_index(drop=True),
        inspections=panel.inspections[panel.inspections[P.SEGMENT_COL].isin(ids)],
        tests=panel.tests[panel.tests[P.SEGMENT_COL].isin(ids)].reset_index(drop=True),
        excluded=panel.excluded,
        n_folds=panel.n_folds,
    )


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--clients", default=",".join(sorted(CLIENTS)))
    p.add_argument("--damage-kind", default="rafeling")
    p.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    p.add_argument("--run", default="latest", help="subdirectory under outputs/benchmark/")
    p.add_argument("--decay-only", action="store_true",
                   help="keep only wegvakken where the score was observed to "
                        "RISE at least once. RESEARCH ONLY: this is the "
                        "October 2026 selection — a model fit on degrading "
                        "segments alone over-predicts a whole network. Results "
                        "are not comparable with a full-panel run.")
    p.add_argument("--train-on-full-panel", action="store_true",
                   help="with --decay-only: fit the learning methods on the "
                        "FULL panel and score them on the decay-only pairs. "
                        "Isolates 'is the test set harder?' from 'is the "
                        "training set smaller and biased?' — only AI and the "
                        "starred variants have a training set at all.")
    p.add_argument("--no-curve-split", action="store_true",
                   help="do not cut a wegvak's history into sub-series on a "
                        "score drop when fitting the AI curves. The mirror of "
                        "--no-resurfacing-rule one layer down: both rules read "
                        "a drop as resurfacing, and if drops are schouw noise "
                        "instead, both are wrong.")
    p.add_argument("--no-resurfacing-rule", action="store_true",
                   help="do not treat a score drop to zero as unrecorded "
                        "resurfacing; the briefing's rule 4 costs 38%% of "
                        "wegvakken and selects for degrading roads")
    args = p.parse_args()

    print("Methods:")
    methods = load_methods()
    if args.no_curve_split:
        for code, m in methods.items():
            if hasattr(m, "split_on_drop"):
                m.split_on_drop = False
                print(f"  {code}: history kept whole, no split on a score drop")
    print(f"  available: {', '.join(sorted(methods))}\n")

    out_dir = args.outputs_dir / "benchmark" / args.run
    out_dir.mkdir(parents=True, exist_ok=True)

    frames, scopes, sources = [], [], []
    for slug in [c.strip() for c in args.clients.split(",") if c.strip()]:
        client_out = outputs_dir(args.outputs_dir, slug)
        ref_path = client_out / "reference.parquet"
        insp_path = client_out / "inspections.parquet"
        if not ref_path.exists() or not insp_path.exists():
            print(f"SKIP {slug}: build its tables first "
                  f"(scripts/build_tables.py --client {slug})")
            continue

        reference, inspections = pd.read_parquet(ref_path), pd.read_parquet(insp_path)
        common = dict(
            treat_zero_drop_as_resurfacing=not args.no_resurfacing_rule,
        )
        train_panel = None
        if args.decay_only and args.train_on_full_panel:
            # Folds are assigned on the wide panel and inherited by the narrow
            # one, so a tested wegvak cannot appear in its own training folds.
            train_panel = build_panel(
                reference, inspections, slug, args.damage_kind,
                require_decay=False, **common,
            )
            panel = build_panel(
                reference, inspections, slug, args.damage_kind,
                require_decay=True, fold_map=train_panel.fold_map, **common,
            )
            print(f"  training population: {len(train_panel.segments)} wegvakken "
                  f"(full panel); scored on {len(panel.segments)} (decay-only)")
        else:
            panel = build_panel(
                reference, inspections, slug, args.damage_kind,
                require_decay=args.decay_only, **common,
            )
        print(panel.summary(), "\n")
        scopes.append(scope_table(panel))
        frames.append(
            run_source(panel, methods, args.damage_kind, slug, train_panel=train_panel)
        )
        sources.append({"client": slug, "reference_sha256": sha256(ref_path),
                        "inspections_sha256": sha256(insp_path)})
        print()

    if not frames:
        raise SystemExit("REFUSED: no source had contract tables to run on.")

    allpairs = pd.concat(frames, ignore_index=True)
    report = P.validate_pairs(allpairs)

    pairs_path = out_dir / "pairs.parquet"
    allpairs.to_parquet(pairs_path, index=False)
    pd.concat(scopes, ignore_index=True).to_csv(out_dir / "scope.csv", index=False, sep=";")
    write_provenance(pairs_path, {
        "damage_kind": args.damage_kind,
        "methods": list(report.methods),
        "sources": sources,
        "n_rows": report.n_rows,
        "n_segments": report.n_segments,
        "n_test_inspections": report.n_test_inspections,
        "resurfacing_rule": not args.no_resurfacing_rule,
        "curve_split_on_drop": not args.no_curve_split,
        # Carried so no artefact built this way can be mistaken for a
        # network-wide result.
        "decay_only": args.decay_only,
        "train_on_full_panel": args.train_on_full_panel,
        "unavailable_methods": [c for c in REGISTRY if c not in methods],
    })

    print(report.summary())
    print(f"\n  -> {pairs_path}")
    print(f"  -> {out_dir / 'scope.csv'}")


if __name__ == "__main__":
    main()
