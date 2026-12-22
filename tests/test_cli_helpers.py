"""Self-check for the shared scripts/ helpers in roadwear.cli."""

from pathlib import Path

import pandas as pd
import pytest

from roadwear.cli import encoder_universe, parse_horizons, run_sweep, save_sweep_bundles


def test_horizons_tolerate_spaces_and_trailing_commas():
    # predict.py's old parser raised ValueError on both of these while
    # evaluate.py's accepted them; the scripts now share one parser.
    assert parse_horizons("12,24,60,120") == (12, 24, 60, 120)
    assert parse_horizons("12, 24") == (12, 24)
    assert parse_horizons("12,24,") == (12, 24)


def test_horizons_reject_nonsense():
    with pytest.raises(ValueError):
        parse_horizons("12,soon")


def test_universe_is_the_features_table_when_there_is_no_reference():
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    assert encoder_universe(df, None) is df


def test_universe_adds_reference_rows_over_shared_columns_only():
    features = pd.DataFrame({"a": [1], "b": ["x"], "only_features": [9]})
    reference = pd.DataFrame({"a": [2, 3], "b": ["y", "z"], "only_ref": [0, 0]})

    universe = encoder_universe(features, reference)

    assert list(universe.columns) == ["a", "b"]
    assert len(universe) == 3
    # the level that exists only in the reference must reach the encoder
    assert set(universe["b"]) == {"x", "y", "z"}


class _Bundle:
    def __init__(self, name):
        self.name = name
        self.saved_to = None

    def save(self, path):
        self.saved_to = Path(path)


def test_sweep_orders_by_mse_and_saves_the_winner(tmp_path, capsys):
    fits = {
        "slow": (_Bundle("slow"), {"mse": 0.9, "r2": 0.1}),
        "fast": (_Bundle("fast"), {"mse": 0.2, "r2": 0.8}),
    }
    results = run_sweep(["slow", "fast"], lambda name: fits[name])

    assert [r[1] for r in results] == ["fast", "slow"]

    out = tmp_path / "m.joblib"
    save_sweep_bundles(results, out, save_all=True)

    assert fits["fast"][0].saved_to == out
    assert (tmp_path / "m_slow.joblib").name == "m_slow.joblib"
    assert fits["slow"][0].saved_to.name == "m_slow.joblib"


def test_sweep_without_save_all_writes_only_the_winner(tmp_path):
    fits = {
        "a": (_Bundle("a"), {"mse": 0.5, "r2": 0.0}),
        "b": (_Bundle("b"), {"mse": 0.1, "r2": 0.0}),
    }
    results = run_sweep(["a", "b"], lambda name: fits[name])
    out = tmp_path / "m.joblib"
    save_sweep_bundles(results, out, save_all=False)

    assert fits["b"][0].saved_to == out
    assert fits["a"][0].saved_to is None
