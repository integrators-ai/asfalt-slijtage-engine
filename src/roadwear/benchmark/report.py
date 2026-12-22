"""The four deliverables, built from ``pairs.parquet`` and nothing else.

The briefing is firm: "De evaluatie levert precies vier visuals. Niet meer."

1. ``method_bars``      trefkans and R2 per method, with bootstrap intervals
2. ``map_layer``        the Delta-planjaar column + legend spec for the dashboard
3. ``delta_histogram``  Delta planjaar, binned by year, weighted by m2
4. ``deklaagtype_table`` one row per deklaagtype, exact and benaderd separated

``method_summary`` is a fifth output but not a fifth visual: it is a CSV of the
ranking and interval metrics (C-index, top-10%-trefkans, dekking van het
interval, and the two within-cell variants), which the briefing asks for but
which belong beside the table rather than on a chart of their own.

Everything reads the pair frame, so every published number traces back to the
rows it came from. Nothing here re-predicts or re-fits.

**Two deliberate deviations from the briefing, both flagged in output.**

*Green/red.* The briefing asks for green above zero and red below. Red/green is
the single most common colour-vision failure, and the two arms here carry the
whole message (uitstelruimte versus risk). The diverging pair used instead is
blue <-> red with a neutral grey midpoint, which separates for every form of
colour blindness. Pass ``briefing_colours=True`` to get green/red back.

*The m2 price.* The briefing wants a budget figure from "de standaard
m2-prijs voor deklaagvervanging", one fixed value. We do not have it. It is a
required argument for the budget annotation; without it the annotation says the
price is missing rather than quietly inventing one.
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from roadwear.benchmark import metrics as M  # noqa: E402
from roadwear.benchmark.pairs import (  # noqa: E402
    AGE_AT_T0_COL,
    AREA_COL,
    DEKLAAGTYPE_COL,
    DEKLAAG_GROUP_COL,
    HEADLINE_BUCKET,
    HORIZON_BUCKET_COL,
    METHOD_COL,
    MIN_CELL_SEGMENTS,
    NO_END_COL,
    PLANYEAR_COL,
    SEGMENT_COL,
    SOURCE_COL,
)

# --- palette (validated: all six checks pass, light surface #fcfcfb) ---------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"

SERIES_1 = "#2a78d6"   # blue   — trefkans
SERIES_2 = "#eb6834"   # orange — R2

# Diverging, per the palette's validated pair. Blue = later than CROW
# (uitstelruimte), red = earlier (risk), grey = agreement.
DIV_POS = "#2a78d6"
DIV_NEG = "#d03b3b"
DIV_MID = "#f0efec"
NO_END_COLOUR = "#898781"

# The briefing's own colours, available on request. Kept so the deviation is a
# switch rather than an argument.
BRIEFING_POS = "#0ca30c"
BRIEFING_NEG = "#d03b3b"

# Methods that appear in the bar chart, in the briefing's order. B3 is absent
# on purpose: it has no score curve, so it has neither trefkans nor R2.
#
# AI0 sits directly before AI: the two differ only in whether the curve is
# re-anchored on the t0 inspection, so adjacent bars read as the price of
# not having one. Everything else keyed on "AI" — the delta-planjaar map,
# the budget — stays on the calibrated variant, which is the method under
# test.
BAR_ORDER = ("BN", "B0", "B1", "B2", "AI0", "AI")

# Delta planjaar classes (briefing, "Delta planjaar klassen").
DELTA_CLASSES = (
    ("later (uitstelruimte)", 1.0, np.inf),
    ("gelijk", -1.0, 1.0),
    ("eerder (risico)", -np.inf, -1.0),
)

PLAN_PERIOD = (2026, 2030)


def _style(ax: plt.Axes) -> None:
    ax.set_facecolor(SURFACE)
    ax.figure.set_facecolor(SURFACE)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)


# --- 1. method bars ----------------------------------------------------------


def method_bars(
    pairs: pd.DataFrame,
    output: Path,
    horizon: str = HEADLINE_BUCKET,
    n_boot: int = 1000,
) -> pd.DataFrame:
    """Trefkans and R2 per method, 95% bootstrap intervals, one headline title.

    Only the headline horizon by default — the briefing's main figure is the
    3-to-5-year bucket, and pooling horizons would hide that every method does
    well at one year simply because a schouw score barely moves in a year.
    """
    sub = pairs[pairs[HORIZON_BUCKET_COL] == horizon]
    rows = []
    for code in BAR_ORDER:
        block = sub[sub[METHOD_COL] == code]
        if block.empty or block["predicted_score"].isna().all():
            continue
        for name, fn in (("trefkans", M.trefkans), ("r2", M.r_squared)):
            ci = M.bootstrap_ci(block, fn, n=n_boot)
            point, lo, hi = ci.point, ci.lo, ci.hi
            rows.append({"method": code, "metric": name, "value": point,
                         "lo": lo, "hi": hi, "n": len(block)})
    table = pd.DataFrame(rows)
    if table.empty:
        raise ValueError(f"no scoreable method at horizon {horizon!r}")

    codes = [c for c in BAR_ORDER if c in set(table["method"])]
    x = np.arange(len(codes))

    # Small multiples, not two bars on one axis. Trefkans lives in 0-100%;
    # R2 runs to -463% for B0, and sharing a scale squashes the trefkans bars
    # — the actual message — into a sliver at the top. Two measures of
    # different scale get two panels.
    fig, axes = plt.subplots(
        1, 2, figsize=(10.0, 4.8), gridspec_kw={"wspace": 0.22}
    )
    panels = (
        (axes[0], "trefkans", SERIES_1, "Trefkans"),
        (axes[1], "r2", SERIES_2, "R² (verklaarde variantie)"),
    )
    for ax, metric, colour, label in panels:
        _style(ax)
        rows_m = [table.loc[(table.method == c) & (table.metric == metric)].iloc[0]
                  for c in codes]
        pct = np.array([100 * r["value"] for r in rows_m])
        lo = np.array([100 * r["lo"] for r in rows_m])
        hi = np.array([100 * r["hi"] for r in rows_m])

        ax.bar(x, pct, 0.62, color=colour, zorder=2)
        ax.errorbar(x, pct, yerr=[np.abs(pct - lo), np.abs(hi - pct)],
                    fmt="none", ecolor=INK_SECONDARY, elinewidth=1.2,
                    capsize=3, zorder=3)
        # One series per panel, so the panel title carries identity and no
        # legend box is needed. Labels sit clear of the bar end, on the side
        # the bar grows toward.
        span = max(abs(pct).max(), 1.0)
        for xi, v in zip(x, pct):
            ax.annotate(
                f"{v:.0f}%", (xi, v), ha="center", fontsize=8,
                color=INK_SECONDARY,
                va="bottom" if v >= 0 else "top",
                xytext=(0, 0.04 * span if v >= 0 else -0.04 * span),
                textcoords="offset points",
            )
        ax.set_title(label, color=INK, fontsize=10, loc="left", pad=8)
        ax.set_xticks(x, codes)
        ax.axhline(0, color=BASELINE, linewidth=1.0, zorder=1)
        ax.margins(y=0.18)
    axes[0].set_ylabel("%", color=INK_SECONDARY, fontsize=9)

    ai = table[(table.method == "AI") & (table.metric == "trefkans")]
    rival = table[(table.method == "B2") & (table.metric == "trefkans")]
    naive = table[(table.method == "BN") & (table.metric == "trefkans")]
    headline = "Trefkans en R² per methode"
    if len(ai) and len(rival):
        headline = (
            f"AsfaltAI {100 * ai['value'].iloc[0]:.0f}% trefkans, "
            f"CROW gekalibreerd {100 * rival['value'].iloc[0]:.0f}%"
        )
        # The briefing's own warning: if the naive carry-forward wins, the
        # trefkans says little. Say so on the figure rather than in a footnote.
        if len(naive) and naive["value"].iloc[0] >= ai["value"].iloc[0]:
            headline += f" — maar naïef doortrekken {100 * naive['value'].iloc[0]:.0f}%"
    fig.suptitle(headline, color=INK, fontsize=13, x=0.012, ha="left", y=0.98)
    fig.supxlabel(
        f"horizon {horizon} jaar · n={table['n'].iloc[0]} toetsinspecties · "
        f"95%-interval uit {n_boot}x bootstrap per weg",
        color=MUTED, fontsize=8, x=0.012, ha="left",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return table


# --- 2. map layer ------------------------------------------------------------


@dataclass(frozen=True)
class MapLegend:
    """What the dashboard needs to render the layer. Data, not a picture."""

    categories: tuple[tuple[str, str], ...]
    reference_method: str
    note: str

    def as_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.categories, columns=["category", "colour"])


def map_layer(
    pairs: pd.DataFrame,
    reference_method: str = "B2",
    ai_method: str = "AI",
) -> tuple[pd.DataFrame, MapLegend]:
    """Per-wegvak Delta planjaar and its class, for the dashboard layer.

    Emitted as data rather than a figure: the dashboard already colours one
    value per wegvak, so this is one extra column plus a legend. Two of the
    categories are not numbers — "CROW geen einde" and "niet in scope" — and
    need their own swatch rather than a position on the scale.
    """
    per_segment = (
        pairs.sort_values("horizon_years")
        .groupby([SOURCE_COL, SEGMENT_COL, METHOD_COL])
        .agg(planyear=(PLANYEAR_COL, "last"), no_end=(NO_END_COL, "last"),
             area_m2=(AREA_COL, "last"))
        .reset_index()
    )
    wide = per_segment.pivot_table(
        index=[SOURCE_COL, SEGMENT_COL, "area_m2"], columns=METHOD_COL,
        values=["planyear", "no_end"], aggfunc="last",
    )
    out = pd.DataFrame({
        "planyear_ai": wide[("planyear", ai_method)],
        "planyear_crow": wide[("planyear", reference_method)],
        "crow_no_end": wide[("no_end", reference_method)].astype(bool),
    }).reset_index()
    out["delta_planyear"] = out["planyear_ai"] - out["planyear_crow"]

    def classify(row) -> str:
        if row["crow_no_end"]:
            return "CROW geen einde"
        d = row["delta_planyear"]
        if not np.isfinite(d):
            return "niet in scope"
        if d >= 3:
            return "AI >= 3 jaar later"
        if d >= 1:
            return "AI 1-3 jaar later"
        if d > -1:
            return "gelijk"
        if d > -3:
            return "AI 1-3 jaar eerder"
        return "AI >= 3 jaar eerder"

    out["delta_class"] = out.apply(classify, axis=1)

    legend = MapLegend(
        categories=(
            ("AI >= 3 jaar later", DIV_POS),
            ("AI 1-3 jaar later", "#86b6ef"),
            ("gelijk", DIV_MID),
            ("AI 1-3 jaar eerder", "#ec835a"),
            ("AI >= 3 jaar eerder", DIV_NEG),
            ("CROW geen einde", NO_END_COLOUR),
            ("niet in scope", "#e1e0d9"),
        ),
        reference_method=reference_method,
        note=(
            "Diverging blue<->red with a neutral midpoint, not the briefing's "
            "green/red: red/green is the most common colour-vision failure and "
            "the two arms carry the whole message. The dashboard's own legend "
            "must switch with the layer — the existing one describes damage "
            "extent, not a delta."
        ),
    )
    return out, legend


# --- 3. delta histogram ------------------------------------------------------


def delta_histogram(
    pairs: pd.DataFrame,
    output: Path,
    reference_method: str = "B2",
    ai_method: str = "AI",
    price_per_m2: float | None = None,
    briefing_colours: bool = False,
) -> dict:
    """Delta planjaar binned by year, weighted by m2, with the three annotations."""
    layer, _ = map_layer(pairs, reference_method, ai_method)
    finite = layer[np.isfinite(layer["delta_planyear"]) & ~layer["crow_no_end"]]
    no_end_m2 = float(layer.loc[layer["crow_no_end"], "area_m2"].sum())

    pos_colour = BRIEFING_POS if briefing_colours else DIV_POS
    neg_colour = BRIEFING_NEG if briefing_colours else DIV_NEG

    d = finite["delta_planyear"].to_numpy()
    w = finite["area_m2"].to_numpy()
    lo, hi = int(np.floor(d.min())), int(np.ceil(d.max()))
    bins = np.arange(lo, hi + 2) - 0.5
    counts, edges = np.histogram(d, bins=bins, weights=w)
    centres = (edges[:-1] + edges[1:]) / 2

    total_m2 = float(layer["area_m2"].sum())
    comparable_m2 = float(w.sum())

    # Single panel. The "geen einde" share used to sit here as a second bar,
    # but at 2.68M m² against a 225k m² distribution it dominated the figure
    # even on its own axis. It is carried in the subtitle instead: the fact
    # matters more than the bar did, and a number states it without costing
    # the distribution its readable range.
    fig, ax = plt.subplots(figsize=(10.0, 4.9))
    _style(ax)

    colours = [pos_colour if c > 0 else neg_colour for c in centres]
    ax.bar(centres, counts, width=0.92, color=colours, zorder=2)
    ax.axvline(0, color=BASELINE, linewidth=1.0, zorder=1)
    ax.set_xlim(lo - 1, hi + 1)
    ax.set_title(
        f"vergelijkbaar: {comparable_m2:,.0f} m² ({100 * comparable_m2 / total_m2:.1f}% "
        f"van het areaal) — CROW geeft {100 * no_end_m2 / total_m2:.1f}% geen einde",
        color=INK_SECONDARY, fontsize=9, loc="left", pad=8,
    )

    uitstel = float((d[d > 0] * w[d > 0]).sum())
    mean_delta = float(np.average(d, weights=w))
    mean_abs = float(np.average(np.abs(d), weights=w))

    lines = [
        f"uitstelruimte: {uitstel:,.0f} m²·jaar",
        f"gemiddelde Δ: {mean_delta:+.2f} jaar · gemiddelde |Δ|: {mean_abs:.2f} jaar (m²-gewogen)",
    ]
    budget = _budget(layer, price_per_m2, ai_method, reference_method)
    lines.append(budget["text"])

    ax.set_xlabel("Δ planjaar (jaren)", color=INK_SECONDARY, fontsize=9)
    ax.set_ylabel("m²", color=INK_SECONDARY, fontsize=9)
    fig.suptitle(
        f"Δ planjaar AsfaltAI − {reference_method}, gewogen met m²",
        color=INK, fontsize=13, x=0.012, ha="left", y=0.98,
    )
    fig.supxlabel(
        "\n".join(lines), color=MUTED, fontsize=8, x=0.012, ha="left", y=0.005,
    )
    # Room under the axes for the three annotation lines; without it they run
    # into the x-axis label.
    fig.tight_layout(rect=(0, 0.11, 1, 0.95))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, facecolor=SURFACE)
    plt.close(fig)

    return {
        "uitstelruimte_m2_jaar": uitstel,
        "mean_delta": mean_delta,
        "mean_abs_delta": mean_abs,
        "no_end_m2": no_end_m2,
        "n_segments": int(len(finite)),
        **budget,
    }


def _budget(
    layer: pd.DataFrame, price_per_m2: float | None, ai: str, ref: str
) -> dict:
    """Budget in the planning period, per method. Needs the m2 price."""
    start, end = PLAN_PERIOD
    m2 = {}
    for name, col in ((ai, "planyear_ai"), (ref, "planyear_crow")):
        inside = layer[col].between(start, end)
        m2[name] = float(layer.loc[inside, "area_m2"].sum())
    if price_per_m2 is None:
        return {
            "budget": None,
            "m2_in_period": m2,
            "text": (
                f"budget {start}-{end}: {m2[ai]:,.0f} m² (AI) vs {m2[ref]:,.0f} m² "
                f"({ref}) — € ONBEKEND: standaard m²-prijs ontbreekt, "
                "lever die aan met --price-per-m2"
            ),
        }
    euros = {k: v * price_per_m2 for k, v in m2.items()}
    return {
        "budget": euros,
        "m2_in_period": m2,
        "text": (
            f"budget {start}-{end} à €{price_per_m2:,.2f}/m²: "
            f"€{euros[ai]:,.0f} (AI) vs €{euros[ref]:,.0f} ({ref}) · "
            f"verschil €{euros[ai] - euros[ref]:+,.0f}"
        ),
    }


# --- 4. the table ------------------------------------------------------------


def deklaagtype_table(
    pairs: pd.DataFrame,
    horizon: str = HEADLINE_BUCKET,
    min_n: int = MIN_CELL_SEGMENTS,
) -> pd.DataFrame:
    """One row per deklaagtype. Exact and benaderd never share a block."""
    sub = pairs[pairs[HORIZON_BUCKET_COL] == horizon]
    rows = []
    for (group, deklaag), block in sub.groupby([DEKLAAG_GROUP_COL, DEKLAAGTYPE_COL], dropna=False):
        n_seg = block[SEGMENT_COL].nunique()
        row = {
            "groep": group,
            "deklaagtype": deklaag,
            "n_wegvakken": n_seg,
            "m2": block.drop_duplicates(SEGMENT_COL)[AREA_COL].sum(),
            "n_toetsinspecties": len(block) // max(block[METHOD_COL].nunique(), 1),
            "suppressed": n_seg < min_n,
        }
        if n_seg >= min_n:
            for code in BAR_ORDER:
                m = block[block[METHOD_COL] == code]
                if m.empty or m["predicted_score"].isna().all():
                    continue
                row[f"trefkans_{code}"] = M.trefkans(m)
                row[f"r2_{code}"] = M.r_squared(m)
            crow = block[block[METHOD_COL] == "B2"]
            ai = block[block[METHOD_COL] == "AI"]
            if len(crow) and len(ai):
                d = M.delta_planyear(ai, crow)
                row["mean_delta"] = d.mean_delta
                row["mean_abs_delta"] = d.mean_abs_delta
                row["pct_crow_geen_einde"] = (
                    crow.drop_duplicates(SEGMENT_COL)[NO_END_COL].mean()
                )
        rows.append(row)

    table = pd.DataFrame(rows)
    # Exact first, then benaderd, each with its own total — never pooled.
    order = {"exact": 0, "benaderd": 1, "uitgesloten": 2}
    table["__o"] = table["groep"].map(order).fillna(3)
    return table.sort_values(["__o", "m2"], ascending=[True, False]).drop(columns="__o")


__all__ = [
    "BAR_ORDER",
    "MapLegend",
    "deklaagtype_table",
    "method_summary",
    "delta_histogram",
    "map_geojson",
    "map_layer",
    "method_bars",
]


# --- the reliability summary (tabular, not a fifth visual) -------------------
#
# The briefing allows exactly four visuals, so these go in the table and the
# printed summary rather than on a chart of their own. They matter more than
# the bar chart's R2 for the claim being tested: trefkans and R2 both reward a
# method for getting the LEVEL right on a near-constant target, while these
# three ask whether it puts the right wegvakken first — which is what a
# maintenance plan is actually built from.


def method_summary(
    pairs: pd.DataFrame,
    horizon: str = HEADLINE_BUCKET,
    source: str | None = None,
) -> pd.DataFrame:
    """Every per-method reliability metric, one row per method."""
    sub = pairs[pairs[HORIZON_BUCKET_COL] == horizon]
    if source is not None:
        sub = sub[sub[SOURCE_COL] == source]

    rows = []
    for code in sorted(sub[METHOD_COL].unique()):
        block = sub[sub[METHOD_COL] == code]
        scored = block["predicted_score"].notna().any()
        age = block[AGE_AT_T0_COL].to_numpy(dtype=float)

        row = {
            "method": code,
            "n_wegvakken": block[SEGMENT_COL].nunique(),
            "n_toetsinspecties": len(block),
            # Ranking: the metrics the maintenance plan is built from.
            "c_index": M.c_index(block),
            "top_decile_trefkans": M.top_decile_hit_rate(block),
        }
        if scored:
            row.update({
                "trefkans": M.trefkans(block),
                "trefkans_m2": M.trefkans(block, weights=block[AREA_COL].to_numpy()),
                "r2": M.r_squared(block),
                "r2_within_mixture": M.r_squared_within_mixture(block, age),
                "mae": M.mae_score(block),
                "juiste_klasse": M.correct_class(block),
            })
        # Within-cell concordance: a matrix method scores exactly 0.5 here by
        # construction, so anything above it is per-wegvak signal and nothing
        # else. It is the sharpest statement of what AsfaltAI adds.
        try:
            row["c_index_within_cell"] = M.c_index_within_cell(block, age)
        except Exception:  # noqa: BLE001 - a cell set too thin is not an error
            row["c_index_within_cell"] = float("nan")

        cov = M.interval_coverage(block)
        if cov is not None:
            row["dekking_interval"] = cov.coverage
            row["dekking_gap_to_80"] = cov.gap_to_target
            row["dekking_n"] = cov.n
        rows.append(row)

    table = pd.DataFrame(rows)
    order = {c: i for i, c in enumerate(BAR_ORDER)}
    table["__o"] = table["method"].map(order).fillna(len(order))
    return table.sort_values("__o").drop(columns="__o").reset_index(drop=True)


def map_geojson(
    layer: pd.DataFrame,
    outputs_dir: Path,
    output: Path,
) -> int:
    """Write the Delta-planjaar layer as GeoJSON the dashboard can load.

    The pair frame deliberately carries no geometry — it is one row per
    (wegvak, toetsinspectie, method) and would repeat each polygon dozens of
    times. The geometry is rejoined here, once per wegvak, from each client's
    reference table, which is also what makes the join auditable: the
    reference parquet is hashed in the run's provenance.

    Written in EPSG:4326, like the delivered artefact, because that is what
    web map clients expect.
    """
    import geopandas as gpd
    from shapely import wkt as shapely_wkt

    from roadwear.clients import outputs_dir as client_outputs
    from roadwear.constants import TARGET_CRS
    from roadwear.schema import GEOMETRY_COL, ID_COL

    blocks = []
    for source, block in layer.groupby(SOURCE_COL):
        ref_path = client_outputs(outputs_dir, source) / "reference.parquet"
        if not ref_path.exists():
            print(f"  WARNING: no reference table for {source}; its wegvakken "
                  "are left out of the GeoJSON")
            continue
        geom = pd.read_parquet(ref_path, columns=[ID_COL, GEOMETRY_COL])
        merged = block.merge(
            geom, left_on=SEGMENT_COL, right_on=ID_COL, how="inner"
        )
        blocks.append(merged)

    if not blocks:
        raise ValueError("no reference geometry found for any source")

    joined = pd.concat(blocks, ignore_index=True)
    gdf = gpd.GeoDataFrame(
        joined.drop(columns=[GEOMETRY_COL]),
        geometry=gpd.GeoSeries(joined[GEOMETRY_COL].map(shapely_wkt.loads), crs=TARGET_CRS),
        crs=TARGET_CRS,
    )
    # "geen einde" and "niet in scope" are categories, not numbers, so the
    # delta column is null there and the dashboard must colour on delta_class.
    output.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_crs("EPSG:4326").to_file(output, driver="GeoJSON")
    return len(gdf)
