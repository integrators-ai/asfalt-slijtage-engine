"""B3 — the Wegbeheer 2019 restlevensduur matrix. Tables not included.

B3 is a lookup, not a curve: deklaaggroep x wegtypegroep x schadeklasse x
leeftijd gives an interval of remaining years, and that is the whole method.
It therefore answers only ``planyear``; ``supports_scores`` is False and
``scores`` returns None, so no R² and no trefkans is computed for it. That is
a property of the method, not a gap in this file.

**CROW holds the copyright on the Wegbeheer 2019 tables, so they are not in
this repo and will not be.** No number from them is reproduced, approximated
or guessed here — only the shape they must have. Without the config file
``available`` is False, the method still imports and registers, every B3
column in the report reads "n.v.t.", and the run continues. Point
``config_path`` at a licensed copy to switch it on.

The expected JSON, which is what a licensee has to transcribe:

    {
      "<deklaaggroep>": {          # geluidsreducerend | dicht | oppervlakbehandeling
        "<wegtypegroep>": {        # "1-2" | "3-7"
          "<klasse>": {            # CROW-146 code: G, L1..L3, M1..M3, E1..E3
            "le3": [a, b],         # age <= 3
            "4":   [a, b],         # ... one key per whole year 4..19
            "ge20": ">5"           # age >= 20; ">5" is the open top interval
          }
        }
      }
    }

``emu`` has no matrix of its own and belongs to no group, so B3 is n.v.t. for
emulsieasfaltbeton — see ``mapping.B3_DEKLAAGGROEP``.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from roadwear.benchmark import mapping
from roadwear.benchmark.crow import CODES
from roadwear.benchmark.methods import PlanYear, register
from roadwear.benchmark.pairs import DEKLAAGTYPE_COL, WEGTYPE_GROUP_COL
from roadwear.benchmark.panel import T0_AGE_YEARS, T0_CLASS, T0_DATE

# Deliberately relative: the scripts take ``--data-dir data`` and resolve from
# the repo root, and this file must not pretend to know where that is.
DEFAULT_CONFIG_PATH = Path("data/_shared/crow_wegbeheer2019.json")

DEKLAAGGROEPEN: tuple[str, ...] = ("geluidsreducerend", "dicht", "oppervlakbehandeling")
WEGTYPEGROEPEN: tuple[str, ...] = (mapping.HIGHER_ORDER, mapping.LOWER_ORDER)

# The matrix is flat below 4 years and above 19, so those rows are one key each
# rather than a run of identical ones.
AGE_FLOOR, AGE_CEILING = 3, 20
AGE_FLOOR_KEY, AGE_CEILING_KEY = "le3", "ge20"
AGE_KEYS: frozenset[str] = frozenset(
    (AGE_FLOOR_KEY, AGE_CEILING_KEY, *(str(a) for a in range(AGE_FLOOR + 1, AGE_CEILING)))
)

# The open top cell: "more than five years left", with no upper bound printed.
OPEN_INTERVAL = ">5"
OPEN_INTERVAL_LOWER = 5.0


class B3ConfigError(ValueError):
    """The Wegbeheer 2019 config does not have the documented shape."""


def validate_tables(tables: object) -> None:
    """Check the config's shape. Raises ``B3ConfigError``.

    Only the shape is checked — the values are a licensed table this code has
    never seen and has no way to sanity-check beyond ``a <= b``.

    Completeness is deliberately NOT required: a licensee may hold only the
    groups or classes their network needs, and a missing cell is answered as
    "no answer" at lookup time. What is required is that every key present is
    one this module knows how to read, so a typo surfaces as a config error
    rather than as a silently empty B3 column.
    """
    if not isinstance(tables, dict) or not tables:
        raise B3ConfigError("config must be a non-empty object keyed on deklaaggroep")

    for groep, per_wegtype in tables.items():
        if groep not in DEKLAAGGROEPEN:
            raise B3ConfigError(
                f"unknown deklaaggroep {groep!r}; expected one of {DEKLAAGGROEPEN}"
            )
        if not isinstance(per_wegtype, dict):
            raise B3ConfigError(f"{groep}: expected an object keyed on wegtypegroep")

        for wegtype, per_class in per_wegtype.items():
            if wegtype not in WEGTYPEGROEPEN:
                raise B3ConfigError(
                    f"{groep}: unknown wegtypegroep {wegtype!r}; "
                    f"expected one of {WEGTYPEGROEPEN}"
                )
            if not isinstance(per_class, dict):
                raise B3ConfigError(f"{groep}/{wegtype}: expected an object keyed on klasse")

            for klasse, per_age in per_class.items():
                if klasse not in CODES:
                    raise B3ConfigError(
                        f"{groep}/{wegtype}: unknown schadeklasse {klasse!r}; "
                        f"expected a CROW-146 code {CODES}"
                    )
                if not isinstance(per_age, dict):
                    raise B3ConfigError(
                        f"{groep}/{wegtype}/{klasse}: expected an object keyed on leeftijd"
                    )
                for age_key, cell in per_age.items():
                    _validate_cell(f"{groep}/{wegtype}/{klasse}/{age_key}", age_key, cell)


def _validate_cell(where: str, age_key: str, cell: object) -> None:
    if age_key not in AGE_KEYS:
        raise B3ConfigError(
            f"{where}: unknown leeftijd key {age_key!r}; expected "
            f"{AGE_FLOOR_KEY!r}, {AGE_CEILING_KEY!r} or a whole year "
            f"{AGE_FLOOR + 1}..{AGE_CEILING - 1}"
        )
    if cell == OPEN_INTERVAL:
        return
    if not isinstance(cell, (list, tuple)) or len(cell) != 2:
        raise B3ConfigError(f"{where}: expected [a, b] or {OPEN_INTERVAL!r}, got {cell!r}")
    a, b = cell
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (a, b)):
        raise B3ConfigError(f"{where}: interval bounds must be numbers, got {cell!r}")
    if a > b:
        raise B3ConfigError(f"{where}: interval is inverted ({a} > {b})")


def age_key(age: float) -> str | None:
    """The matrix row for a surface age, clipped at both ends.

    Ages are whole years in the panel (inspection year minus maintenance
    year); anything fractional is rounded to the nearest year, because the
    matrix has no finer resolution to offer.
    """
    if age is None or not np.isfinite(age):
        return None
    years = int(round(float(age)))
    if years <= AGE_FLOOR:
        return AGE_FLOOR_KEY
    if years >= AGE_CEILING:
        return AGE_CEILING_KEY
    return str(years)


@dataclass
class RestlevensduurMatrix:
    """B3: remaining life straight out of the Wegbeheer 2019 tables."""

    config_path: Path = DEFAULT_CONFIG_PATH
    code: str = "B3"
    name: str = "B3 — Wegbeheer 2019 restlevensduur"
    supports_scores: bool = False
    available: bool = False
    tables: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.reload()

    def reload(self) -> None:
        """Load the config if it is there. A missing file is not an error.

        A file that IS there but malformed raises: silently falling back to
        "n.v.t." would turn a typo in a hand-transcribed table into an empty
        column that nobody notices.
        """
        path = Path(self.config_path)
        if not path.exists():
            self.tables, self.available = {}, False
            return
        tables = json.loads(path.read_text(encoding="utf-8"))
        validate_tables(tables)
        self.tables, self.available = tables, True

    def fit(self, panel, train_segments: pd.DataFrame) -> None:
        """Nothing to learn: the matrix is a published constant."""

    def scores(self, segments: pd.DataFrame, ages_years: np.ndarray) -> np.ndarray | None:
        """None, always. B3 has no score curve — see the module docstring."""
        return None

    def lookup(self, groep: str | None, wegtype: str, klasse: object, age: float):
        """``(lo, hi)`` remaining years, or None when the matrix has no answer.

        Two rules the briefing fixes and that are easy to get backwards:

        * **A class absent from a table means the guideline is already
          reached**, not that the cell is missing. The tables only list the
          classes that still have life left in them, so falling through to
          "unknown" would quietly excuse the worst wegvakken. Remaining life
          is 0, i.e. the planjaar is now.
        * **``">5"`` is open at the top.** Its lower bound is 5 and its upper
          bound is not a number, so ``hi`` is NaN rather than an invented cap.
        """
        if groep is None or not isinstance(klasse, str):
            return None
        per_class = self.tables.get(groep, {}).get(wegtype)
        if per_class is None:
            return None
        if klasse not in per_class:
            return 0.0, 0.0
        key = age_key(age)
        if key is None:
            return None
        cell = per_class[klasse].get(key)
        if cell is None:
            return None
        if cell == OPEN_INTERVAL:
            return OPEN_INTERVAL_LOWER, float("nan")
        return float(cell[0]), float(cell[1])

    def planyear(self, segments: pd.DataFrame) -> PlanYear:
        """Year of t0 plus the LOWER bound of the interval.

        The lower bound is the point estimate on purpose: a beheersysteem
        schedules the earliest year the wegvak might need work, so planning on
        ``b`` would mean planning to be late. ``lo``/``hi`` carry the full
        interval for the interval score.

        ``no_end`` is never set — the matrix always terminates. A wegvak B3
        cannot answer for (emu, or a cell the licensed table omits) gets NaN
        with ``no_end`` False, which reads as "n.v.t.", not as "never".
        """
        n = len(segments)
        year = np.full(n, np.nan)
        lo_out, hi_out = np.full(n, np.nan), np.full(n, np.nan)

        groepen = segments[DEKLAAGTYPE_COL].map(mapping.B3_DEKLAAGGROEP)
        for i, (_, row) in enumerate(segments.iterrows()):
            t0 = row[T0_DATE]
            if pd.isna(t0):
                continue
            found = self.lookup(
                groepen.iloc[i], row[WEGTYPE_GROUP_COL], row[T0_CLASS], row[T0_AGE_YEARS]
            )
            if found is None:
                continue
            a, b = found
            year[i] = lo_out[i] = t0.year + a
            hi_out[i] = t0.year + b
        return PlanYear(
            year=year, lo=lo_out, hi=hi_out, no_end=np.zeros(n, dtype=bool)
        )


B3 = register(RestlevensduurMatrix())

__all__ = [
    "AGE_KEYS",
    "B3",
    "DEFAULT_CONFIG_PATH",
    "OPEN_INTERVAL",
    "B3ConfigError",
    "RestlevensduurMatrix",
    "age_key",
    "validate_tables",
]
