"""Helpers shared by the scripts/ entry points.

Lives in the library rather than in scripts/ so the imports resolve the normal
way, instead of relying on the interpreter putting the script's own directory
on sys.path.
"""

from pathlib import Path
from typing import Callable, Sequence

import pandas as pd


def parse_horizons(value: str) -> tuple[int, ...]:
    """Parse a ``--horizons`` value like ``"12,24,60,120"`` into months.

    Tolerates spaces and trailing commas. The four scripts that take this flag
    had two different parsers: the evaluate pair stripped and skipped blanks,
    the predict pair did neither, so ``--horizons "12, 24"`` worked in one and
    raised ValueError in the other.
    """
    return tuple(int(x.strip()) for x in value.split(",") if x.strip())


def encoder_universe(
    features_df: pd.DataFrame, reference_df: pd.DataFrame | None
) -> pd.DataFrame:
    """Rows to fit the scaler and one-hot encoder over.

    Defaults to the features table. Passing the reference table as well widens
    the categorical vocabulary to levels that only occur outside the training
    set — without it those rows encode as all-zero one-hots at inference time
    and their predictions collapse toward the training mean. See
    ``training.fit_model``'s ``feature_universe``.
    """
    if reference_df is None:
        return features_df
    common = [c for c in features_df.columns if c in reference_df.columns]
    universe = pd.concat(
        [features_df[common], reference_df[common]], ignore_index=True
    )
    print(
        f"Encoder universe: features({len(features_df)}) ⊎ reference({len(reference_df)}) "
        f"= {len(universe)} rows over {len(common)} shared columns."
    )
    return universe


def save_sweep_bundles(
    results: Sequence[tuple[float, str, object, dict]],
    output: Path,
    save_all: bool,
) -> None:
    """Write the best bundle to ``output``, optionally every other one beside it.

    ``results`` is the sweep's ``(score, name, bundle, metrics)`` rows, already
    sorted best-first.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    if save_all and len(results) > 1:
        for _, name, bundle, _ in results:
            path = output.with_name(f"{output.stem}_{name}{output.suffix}")
            bundle.save(path)
            print(f"Saved {name} bundle → {path}")
    _, best_name, best_bundle, _ = results[0]
    best_bundle.save(output)
    print(f"Saved {best_name} bundle (best) → {output}")


def run_sweep(
    names: Sequence[str],
    fit: Callable[[str], tuple[object, dict]],
) -> list[tuple[float, str, object, dict]]:
    """Fit every named model and return ``(mse, name, bundle, metrics)``, best first.

    Every model is fit on the same train/test split — ``train_test_split`` is
    keyed on the random state, not the estimator — so the MSEs are comparable.
    """
    results = []
    for name in names:
        bundle, metrics = fit(name)
        results.append((metrics["mse"], name, bundle, metrics))
        print(f"  {name:<22} MSE: {metrics['mse']:.4f}  R²: {metrics['r2']:.4f}")
    results.sort(key=lambda r: r[0])
    return results


__all__ = [
    "encoder_universe",
    "parse_horizons",
    "run_sweep",
    "save_sweep_bundles",
]
