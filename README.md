# roadwear — road-damage forecasting

Forecasts per-segment asphalt damage (rafeling / scheurvorming) at 1/2/5/10-year
horizons. Two client networks are implemented — the **Province of Utrecht** and
the **Gemeente Utrecht** — but nothing in the modelling code knows which one it
is looking at.

## The shape of it

```
[ national layers ]  ->  [ client adapter ]  ->  [ two tables ]  ->  [ training, inference ]
     generic                client-specific        the contract          generic
  BGT, AHN, intensity,    roadwear/clients/      roadwear/schema.py    everything else
  trees — data/_shared/   <slug>.py              reference +
                                                 inspections
```

Only the middle box is per-client. A new client means one new module under
`roadwear/clients/` and a line in its registry; it does not mean touching the
feature spec, the models, the evaluation or the delivery path.

The method itself is **macro factors → random forest → exponential decay
parameters per wegvak** (`damage = p1 + exp(p2·x)`). That is the curve track,
and it is still research. What currently ships is the direct score model, for a
measured reason — see [Why the score model and not the
curve](#why-the-score-model-and-not-the-curve).

| | what it predicts | where it lives | status |
|---|---|---|---|
| **curve** | `p1, p2` per wegvak | `training.py`, `multitask.py` | research |
| **score** | the 0–3 damage score directly, with road age as an input | `score_model.py` | **production** |

---

## Install

```bash
uv sync          # installs roadwear in editable mode
uv run pytest    # 211 tests, ~5s — run this first, it needs no data
```

Without `uv`: `pip install -e .` into any Python ≥3.12 venv.

The test suite is deliberately data-free. It runs against synthetic tables from
`tests/fixtures.py` that satisfy the same contract the real adapters do, so the
repo can be checked out and exercised without the 43 GB of national layers.
`python tests/fixtures.py` prints what a valid pair of tables looks like.

## Repository layout

```
src/roadwear/
  schema.py             THE CONTRACT: the two tables, their columns, their validators
  clients/              the only client-specific code in the repo
    __init__.py         registry + path helpers; read this before adding a client
    provincie_utrecht.py
    gemeente_utrecht.py
  layers/               national/regional layers — one module per layer, reader + join
    bgt.py  ahn.py  intensity.py  trees.py
    __init__.py         attach_macro_factors(): the whole left-hand box
  curves.py             exp_decay_2p + the scipy fit
  timeseries.py         inspection history -> monotone sub-series -> per-segment coefficients
  features.py           feature spec, scaler/encoder
  models.py             the regressor registry behind --models
  training.py           curve regressor, one damage kind
  multitask.py          curve regressor, D kinds at once
  score_model.py        the no-curve path: (features, age) -> score
  inference.py          evaluate a predicted curve at a horizon
  forecast.py           a whole curve per wegvak, levelled onto its last reading
  publish.py            push a built artefact to a hosting dashboard
  evaluation.py         predicted vs fitted curve, per horizon
  delivery.py           calibration gate + provenance for the delivered artefact
  cli.py                helpers shared by scripts/
scripts/
  build_tables.py       raw export -> the two contract tables, per client
  build_gbor_tables.py  re-anchor + scope those tables onto a GBOR asset export
  run_production.py     THE product — guarded, one command per client+kind
  deliver_geojson.py    writes the client schema; called by run_production.py
  export_predictions.py curves for a dashboard, one file per damage kind
  publish.py            push this client's artefacts to a dashboard
  (everything else)     research entry points
data/                   raw inputs — .gitignored
models/<client>/        trained .joblib bundles — .gitignored
outputs/<client>/       contract tables, predictions, GeoJSON — .gitignored
notebooks/              read-only record of findings; no pipeline logic
LICENSE                 MIT
tests/                  self-checks, plus the synthetic fixture
```

## Data layout

National and regional layers are shared by every client and live under
`data/_shared/`. Each client's own export lives under `data/<slug>/`, and
nothing reaches across from one client directory into another.

```
data/
├── _shared/                                        (~43 GB)
│   ├── BGT/
│   │   ├── bgt_wegdeel.gml
│   │   ├── bgt_overbruggingsdeel.gml
│   │   └── bgt_weginrichtingselement.gml
│   ├── AHN/
│   │   └── *.tif                                   rasters; kaartbladindex.json ignored
│   ├── Fileradar_AI_Intensiteiten_Werkdag.geojson  regional intensity (default)
│   ├── Intensiteiten_beide_richtingen_weekdag.json legacy intensity, province coverage
│   └── Assetdata_Bomen.json                        tree assets
├── provincie-utrecht/
│   ├── Rapport_globale_inspecties.xls              damage inspections
│   └── 240226 Excel Textuur Scheuren PU 2026.xlsx  GBOR asset list
└── gemeente-utrecht/
    ├── export hoofdinfra wegdelen.xlsx             asset export (one survey per segment)
    └── Inspectiedata wegdelen.xlsx                 inspection history, 22k rows, 2011–2025
```

Two things that look wrong but are not:

* **Fileradar and the tree assets are under `_shared/` although one party
  delivered each.** They are regional in coverage, so filing them under the
  client who happened to hand them over would make every other client reach
  across into that directory. That reach-through is what the layout removes.
* **Tree density inside the municipality is a severe undercount.**
  `Assetdata_Bomen.json` holds province-owned trees only; city street trees are
  not in any file we have. It is a shared layer with a known hole, not one
  client's asset. (It is also not currently a model input — see
  [Known gaps](#known-gaps).)

---

# The contract

Two tables are the whole interface between a client and the models. They are
defined and validated in `roadwear/schema.py`.

**`reference.parquet`** — one row per wegvak, inference-shaped. The macro
factors, the asset attributes as IMBOR codes, the maintenance year the age axis
is measured from, the geometry as WKT, and the delivery fields only that client
can source (`road_nr`, `road_km_start`, `road_km_end`).

**`inspections.parquet`** — one row per segment-inspection, training-shaped.
The reference columns joined onto an inspection history, plus `age_months` at
the time of *that* inspection and `score_<kind>` per damage kind. A client with
no inspection history has a reference table only, and is inference-only until
it gets one.

Validation runs before anything is written, so an adapter that forgets a column
fails at build time naming it. Three rules are enforced rather than reported:

* **Macro factors must be fully populated.** A NaN there means a national-layer
  join missed those segments. Left through it crashes the forest, or is
  silently absorbed by `HistGradientBoosting` — two different failures from one
  cause.
* **Segment ids must be unique in a reference table.** One row per
  segment-*inspection* read as an inference table produces several predictions
  per wegvak and puts the same segment on both sides of any ungrouped split.
* **No inspection may predate its segment's last maintenance.** It describes a
  surface that no longer exists.

Null categoricals and missing maintenance years are legitimate and are
reported, not refused.

## Adding a client

Write `src/roadwear/clients/<slug>.py` exposing `SLUG`, `NAME`, `RAW`,
`INTENSITY_SOURCES`, `DESIGN_LIFE_YEARS` and
`build_tables(client_dir, shared_dir, intensity_source)`, then add it to
`CLIENTS` in `clients/__init__.py`. The adapter's job is:

1. read that client's raw export and give its rows a geometry;
2. map its attribute vocabulary onto IMBOR codes;
3. call `layers.attach_macro_factors` for the national inputs;
4. return `(reference, inspections)`.

`tests/fixtures.py` is the executable specification of what those two tables
must look like, and `tests/test_schema.py` runs every registered adapter
through the interface checks.

Both tables come out of one call because the expensive part — joining the
national layers — is shared between them, and for the province that join reads
8 GB of BGT and every AHN raster.

**The real onboarding cost is the IMBOR mapping**, and it does not shrink. A
client whose vocabulary cannot be mapped unambiguously leaves those categorical
columns NaN, which the one-hot encoder absorbs — at a measured cost, see
`make_score_spec` in `score_model.py`.

---

# Production track

**This is the product.** One command per client and damage kind:

```bash
uv run python scripts/run_production.py --client gemeente-utrecht --damage-kind rafeling
uv run python scripts/run_production.py --client gemeente-utrecht --damage-kind scheurvorming
```

It runs `outputs/<client>/reference.parquet` → score model →
`outputs/<client>/delivery_<kind>.geojson`, and writes a `.provenance.json`
sidecar beside each file. Use `--dry-run` to see the command and the input
checks without executing.

### What it needs

| input | build it with |
|---|---|
| `outputs/<client>/reference.parquet` | step 1 below |
| `outputs/<client>/inspections.parquet` | step 1 below |
| `models/<client>/score_model_<kind>.joblib` | step 2 below |

`run_production.py` refuses with exit code 1 and names anything missing.

### Rebuilding those inputs from scratch

```bash
# 1) both contract tables, in one pass over the raw export and the national
#    layers. The slow step — it reads every AHN raster, and for the province
#    the 8 GB BGT set as well.
uv run python scripts/build_tables.py --client gemeente-utrecht

# 2) train, per damage kind. --select-by spearman because the deliverable is a
#    ranking of segments, not a calibrated magnitude.
uv run python scripts/train_score.py outputs/gemeente-utrecht/inspections.parquet \
    --from-observations --label-col score_rafeling --damage-kind rafeling \
    --models all --select-by spearman \
    --output models/gemeente-utrecht/score_model_rafeling.joblib \
    --metrics outputs/gemeente-utrecht/score_metrics_rafeling.json \
    --oof outputs/gemeente-utrecht/score_oof_rafeling.csv
```

Repeat step 2 with `--label-col score_scheurvorming --damage-kind scheurvorming`
for the other kind. Step 1 is shared.

### The two gates

Both are enforced in `deliver_geojson.py` **before anything is written**, and
the production path never passes `--allow-uncalibrated`:

* **Calibration.** The 1-year predicted mean is compared to the observed mean
  over the inspection record. Above `--max-calibration-ratio` (default 2.0) the
  run exits 1 having written nothing.
* **`keep_flat`.** A curve bundle trained with `keep_flat=False` is refused
  outright. It only ever saw degrading segments, so it cannot predict that a
  road stays fine.

Current figures:

| kind | predicted mean (1 yr) | observed mean | ratio | inspections |
|---|---|---|---|---|
| rafeling | 0.27 | 0.40 | 0.68 | 17 711 |
| scheurvorming | 0.36 | 0.22 | 1.64 | 18 158 |

### The delivered schema

Twelve properties per feature, fixed order, agreed with the client:

```
road_nr, road_km_start, road_km_end, wegvakonderdeel_bgt_guid,
{1,2,5,10}_year_prediction, theoretische_levensduur,
wegvakonderdeel_jaar_laatste_onderhoud, theoretische_onderhoudsjaar,
wegvakonderdeel_tijd_laatste_onderhoud
```

`deliver_geojson.py` reads the reference table and nothing else — no raw client
file — because the three fields only a client can source are carried there by
its adapter:

* `road_nr` — the road number. The province has real ones; the gemeente has
  none, so its adapter fills the street name and 386 segments come out null.
* `road_km_*` — kilometre registration. Populated for the hectometered province
  network, null for the gemeente.
* `theoretische_levensduur` — the client's `DESIGN_LIFE_YEARS` table, because
  the gemeente export's own "theoretisch eindjaar" column is empty (0/3346).

`{1,2,5,10}_year_prediction` are integers on a 1–9 scale. Pass `--native-scale`
for the raw 0–3 score instead. The sidecar always records both.

### Provenance

Every delivered file gets `<output>.provenance.json`, and every built table
gets one too, so the chain runs raw → reference → model → delivery with a
sha256 at each link:

```json
{
  "written_at": "...",
  "client":     "gemeente-utrecht",
  "model":      { "path": "...", "sha256": "...", "kind": "score",
                  "regressor": "ExtraTreesRegressor", "damage_kind": "rafeling" },
  "reference":  { "path": "...", "sha256": "..." },
  "as_of_year": 2025, "scale": "1-9 delivery", "n_features": 3341,
  "horizon_mean_0_3": { "1yr": 0.2732, "...": "..." },
  "calibration": { "ratio": 0.683, "max_ratio": 2.0, "passed": true },
  "allow_uncalibrated": false
}
```

### Why the score model and not the curve

On the 0–3 damage scale, against the gemeente inspection record:

| | 1 yr | 2 yr | 5 yr | 10 yr |
|---|---|---|---|---|
| observed record | 0.40 | — | — | — |
| score model | 0.27 | 0.28 | 0.31 | 0.31 |
| curve, as shipped Oct 2026 | **1.80** | 1.90 | 2.18 | 2.57 |
| curve, retrained `--keep-flat-curves` | 0.80 | 0.85 | 1.02 | 1.29 |

The October delivery used `--curve-model` with a bundle trained at
`keep_flat=False`: `filter_inliers` had dropped 1 790 of 3 029 training rows —
precisely the flat "no damage ever developed" segments — so the model was fit
on degrading roads only and then applied to a network where 68% of inspections
are zero damage. It put 2 258 of 3 341 segments at the worst score. The two
models rank the network at Spearman **−0.10 … −0.19** of each other: in nearly
opposite order.

Retraining with `--keep-flat-curves` recovers most of it but still lands at
1.995 against the 2.0 limit. Until that margin is real, the curve stays a
research track.

---

# Publishing to a dashboard

The forecasts are hosted by a separate dashboard
([`asphalt-dashboard-poc`](../asphalt-dashboard-poc)), which is an **artefact
registry**: it stores what this repo built and never recomputes any of it. The
line between the two is that this repo owns everything derived from a
measurement or a model, and the dashboard owns everything derived from a
decision — its NPDW afwegingskader, its plans, its programme, its tenants.

```
outputs/<client>/reference.parquet      --publish-->  segments      (supersede)
outputs/<client>/inspections.parquet    --publish-->  inspections   (accumulate)
outputs/<client>/predictions_<kind>.pq  --publish-->  predictions   (version)
outputs/benchmark/<run>/pairs.parquet   --publish-->  benchmark     (version)
```

## One file per damage kind

```bash
uv run python scripts/export_predictions.py --client gemeente-utrecht \
    --damage-kind rafeling \
    --model models/curve_model_gemeente_rafeling_reanchored.joblib
```

One row per wegvak with its whole curve sampled densely, so whoever draws it
needs to know nothing about the model. This is the only place a `.joblib` is
opened on the way to a dashboard. `roadwear/forecast.py` is the module behind
it, and it does three things the dashboard used to do off a second copy of this
code — clipping to the 0-3 scale, cutting the history into monotone runs, and
**calibrating the curve onto the segment's latest reading**.

That last one is the thing a feature-only regressor cannot do for itself: it
predicts `p1, p2` from segment features, so nothing makes its curve agree with
that segment's own inspections, and left alone it puts segments at score 3
whose last six readings are all 0. `curves.solve_shift` answers it with a third
parameter:

```
y = p1 + e^(p2·(x + p3))        p3 = ln(y_last - p1) / p2 - x_last
```

A shift in time is a scale on the exponential term, so the rate and the floor
are untouched and the curve keeps its shape and its ordering of segments. That
is what makes `p3` the honest knob — moving `p1` instead changes where the
curve bottoms out, which is a claim about the surface rather than about when
its clock started, and drove `p1` to -17 on old segments when the benchmark
did it that way.

**This is the same function `benchmark/methods/asfalt_ai.py` calls.** The `AI`
method is the calibrated variant and `AI0` is `p3 = 0`, so the curve exported
to a dashboard is the curve the benchmark scored, and the gap between those two
rows is the measured worth of one inspection point. That is the whole reason
`forecast.py` does not carry its own inverse.

**The anchor is a date and does not move for calibration.** It dates `x = 0`
and is a fact about the surface — the recorded maintenance date, or the
inferred date of a renewal the asset register missed. `p3` is the model's
calibration. An earlier version conflated them by moving the anchor, which
produced the same curve and two problems: a segment cleaner than a brand-new
road inverted to an anchor in the future, and every reading had to be shifted
by the same offset to stay on the axis.

Measured, `as_of` 2025, `--reanchor` (the default):

| client | kind | with a usable run | calibrated | median p3 |
|---|---|---|---|---|
| gemeente | rafeling | 2 392 / 3 346 | 2 392 | -4.3 yr |
| gemeente | scheurvorming | 2 483 / 3 346 | 2 483 | -8.7 yr |
| provincie | rafeling | 5 629 / 10 033 | 5 629 | -4.8 yr |
| provincie | scheurvorming | 5 683 / 10 033 | 5 683 | -6.8 yr |

Every median is negative on both sources: the surface behaves younger than its
recorded age, i.e. the models are systematically pessimistic against the
surveys.

`--reanchor/--no-reanchor` must match how the bundle was trained. The gemeente
curve bundles are the `_reanchored` ones; getting it wrong cuts the inspection
history differently than the training table was cut, which moves every age and
every forecast with it, silently. It is recorded in the artefact's provenance.

## Pushing

```bash
export ASPHALT_OPERATOR_KEY=...
uv run python scripts/publish.py --client gemeente-utrecht --to https://dash.example
uv run python scripts/publish.py --client gemeente-utrecht --to ... --skip-unchanged
uv run python scripts/publish.py --client gemeente-utrecht --to ... --dry-run
```

The wire format is the file on disk **byte for byte**, with its
`.provenance.json` as the manifest, so the sha256 the dashboard checks on
arrival is the one written here. That makes the chain raw -> tables -> model ->
artefact -> dashboard verifiable at every link rather than only at the ones
inside this repo. A missing sidecar is refused rather than sent with an empty
manifest: it would mean the file was produced by something that did not record
where it came from.

Two things ride on the segments manifest because they are the client module's
knowledge and not the build's:

* **`DESIGN_LIFE_YEARS`** — the dashboard prices deklaagvervanging against it,
  and the gemeente export's own "theoretisch eindjaar" column is empty.
* **`layers.shared_fingerprint`** — which vintage of `data/_shared/` the macro
  factors were joined from. The point of recording it is blast radius: a
  client's own export going stale is one client's problem, a shared layer
  changing invalidates *every* client's covariates at once, and without a
  version per layer the only safe response is to rebuild everything. It is
  hashed over each file's name and size, not its content — the AHN set alone is
  tens of GB and these directories change by re-delivery, not by in-place edit.

The pair frame is the one artefact that is sliced before sending. It covers
every client in one file by design — that is what makes the comparison fair —
and the dashboard is per-tenant, so `publish.py` filters on `bron` and records
the parent file's sha256 as `derived_from`.

`publish.py` uses `urllib`, not `requests`: it is one multipart POST and the
stdlib does it in thirty lines.

## Bundles pickled before the rename

`pu_roads` became `roadwear`, and joblib stores the fully-qualified class path,
so every `.joblib` trained before the rename fails to unpickle. `roadwear`
registers module aliases at import time (`roadwear/__init__.py`) rather than
retraining months of fits. It works because the rename moved modules without
renaming a class or changing an attribute; a future rename that really moves a
pickled class needs a `find_class` hook, not another line there.

# Research tracks

None of these are gated and none of their outputs are for delivery. They all
read the same two contract tables, so every track works on any client that has
an adapter.

## A. Province curve model — the `p1, p2` goal

```bash
# the contract tables (reference is also what production reads)
uv run python scripts/build_tables.py --client provincie-utrecht

# training-shaped: one row per segment-series, with fitted p1/p2
uv run python scripts/build_curves_province.py \
    --output outputs/provincie-utrecht/curves_2p.parquet

# train. --keep-flat-curves matters: without it ~64% of rows are dropped and
# the model cannot predict that a road stays undamaged.
uv run python scripts/train.py outputs/provincie-utrecht/curves_2p.parquet \
    --models all --keep-flat-curves \
    --reference outputs/provincie-utrecht/reference.parquet \
    --output models/provincie-utrecht/forecast_model_2p.joblib

# evaluate on the same held-out split fit_model used
uv run python scripts/evaluate.py \
    models/provincie-utrecht/forecast_model_2p.joblib \
    outputs/provincie-utrecht/curves_2p.parquet \
    --damage-threshold 1.66 --tolerance 0.33 \
    --horizons 12,24,60,120 --output outputs/provincie-utrecht/metrics.json

# predict + enrich with geometry
uv run python scripts/predict.py \
    models/provincie-utrecht/forecast_model_2p.joblib \
    outputs/provincie-utrecht/reference.parquet \
    --output outputs/provincie-utrecht/predictions.csv \
    --as-of 2025 --score-divisor 20 --clip-min 1 --clip-max 9

uv run python scripts/enrich_with_geometry.py \
    outputs/provincie-utrecht/predictions.csv \
    --output outputs/provincie-utrecht/predictions.geojson [--with-road-metadata]
```

`build_tables.py` and `build_curves_province.py` both default to the Fileradar
intensity source. Pass `--intensity-source legacy` to both, or neither — a
model trained on one source cannot be applied to a reference built from the
other. The column names differ and `detect_intensity_cols` raises rather than
let the two mix.

`enrich_with_geometry.py` re-reads the 8 GB BGT set. The gemeente path avoids
this by keeping geometry as WKT in its reference table.

## B. Gemeente score model

Same two commands as the production track's rebuild steps. The research
interest is in the leaderboard and the out-of-fold predictions rather than the
GeoJSON:

```bash
uv run python scripts/predict_score.py \
    models/gemeente-utrecht/score_model_rafeling.joblib \
    outputs/gemeente-utrecht/reference.parquet \
    --as-of 2025 \
    --output outputs/gemeente-utrecht/score_predictions_rafeling.csv \
    --geojson outputs/gemeente-utrecht/score_predictions_rafeling.geojson
```

Held out, grouped by segment so no guid spans the split — `extra_trees` won
both kinds:

| kind | rho | MAE | acc | age-only rho | OOF rho |
|---|---|---|---|---|---|
| rafeling | +0.42 | 0.430 | 0.688 | +0.15 | +0.44 |
| scheurvorming | +0.30 | 0.333 | 0.774 | +0.16 | +0.30 |

The `--oof` CSV is the honest per-segment artefact. Scoring the 2025
predictions against those same segments' 2024–25 inspections gives rho
+0.72/+0.82, but they are in the training set — that measures fit, not
generalisation.

`jaar van aanleg` uses 1900 as an unknown-value sentinel (14 segments; every
real maintenance column bottoms out at 1950). Those are imputed with the mean
year over segments that have one — 2007 — and tagged
`maintenance_year_source = imputed_mean`. The 5 segments with no year at all
stay NaN and are dropped.

## C. Gemeente curve model, and what re-anchoring buys

```bash
uv run python scripts/build_curves_gemeente.py \
    --damage-kind rafeling --reanchor-splits \
    --output outputs/gemeente-utrecht/curves_dims_rafeling.parquet
```

`--reanchor-splits` is the single largest effect measured on this source.
Without it every sub-series is anchored to the same recorded maintenance year,
so a post-maintenance sub-series gets a synthetic zero-damage point 47–57 years
before its first reading, flattening the fit toward `p2 = 0`. Held-out
rafeling, 248 segments, threshold 1.66:

| horizon | recall (default) | recall (re-anchored) | precision (re-anchored) |
|---|---|---|---|
| 1 yr | 0.28 | **0.57** | 0.26 |
| 2 yr | 0.31 | **0.53** | 0.29 |
| 5 yr | 0.33 | **0.72** | 0.54 |
| 10 yr | 0.71 | **0.93** | 0.73 |

It stays off by default because it changes the training table for every caller,
including the province pipeline whose published metrics were produced without
it.

> `build_curves_gemeente.py` always emits **both** CROW dimensions
> (`p1_omvang/p2_omvang`, `p1_ernst/p2_ernst`) — see track D. The
> single-dimension `p1`/`p2` parquets and `curve_model_gemeente_*_reanchored`
> bundles still in `outputs/` and `models/` came from the pre-November version
> of this script and cannot be regenerated with it. The omvang half of the
> current output is their direct successor.

## D. Ernst and omvang as two curves

A CROW 146/147 observation is a *pair* of ordinals, not one value. The letter
is **ernst** — how severe the damage is (`L` licht / `M` matig / `E` ernstig) —
and the digit is **omvang** — how much of the segment it covers (`1` geringe /
`2` enige / `3` grote). `G` is geen schade, zero on both. The gemeente glues
them together (`L2`); the province spells the pair out (`L, Enige omvang`).
Everything else in the pipeline keeps only the omvang half.

This track fits both, from the same inspection column under two different maps
(`CROW_ERNST_MAP` / `CROW_OMVANG_MAP` in `constants.py`), and feeds them to the
multi-task regressor as two "kinds":

```bash
uv run python scripts/build_curves_gemeente.py --damage-kind rafeling \
    --reanchor-splits --output outputs/gemeente-utrecht/curves_dims_rafeling.parquet

uv run python scripts/train_multitask.py \
    outputs/gemeente-utrecht/curves_dims_rafeling.parquet \
    --damage-kinds omvang,ernst \
    --reference outputs/gemeente-utrecht/reference.parquet \
    --models all --output models/gemeente-utrecht/curve_model_dims_rafeling.joblib

uv run python scripts/predict_multitask.py \
    models/gemeente-utrecht/curve_model_dims_rafeling.joblib \
    outputs/gemeente-utrecht/reference.parquet \
    --output outputs/gemeente-utrecht/predictions_dims_rafeling.csv

uv run python scripts/evaluate_multitask.py \
    models/gemeente-utrecht/curve_model_dims_rafeling.joblib \
    outputs/gemeente-utrecht/curves_dims_rafeling.parquet \
    --output outputs/gemeente-utrecht/curve_metrics_dims_rafeling.json
```

Output carries `predicted_p{1,2}_omvang`, `predicted_p{1,2}_ernst` and
`{omvang,ernst}_{1,2,5,10}_year_prediction` per segment.

Held-out recall (rafeling, re-anchored, 248 segments, threshold 1.66):

| horizon | omvang | ernst |
|---|---|---|
| 1 yr | 0.50 | 0.55 |
| 2 yr | 0.49 | 0.60 |
| 5 yr | 0.70 | 0.75 |
| 10 yr | 0.93 | 0.94 |

Caveat: only the primary dimension's drops split a series into sub-series
(`--primary-dimension`, default `omvang`). A drop in ernst alone is read as
inspector disagreement rather than resurfacing.

The province multi-task variant is the same machinery over real damage kinds:

```bash
uv run python scripts/build_features_multitask.py \
    --damage-kinds rafeling,scheurvorming \
    --output outputs/provincie-utrecht/curves_multitask.parquet
uv run python scripts/train_multitask.py \
    outputs/provincie-utrecht/curves_multitask.parquet \
    --damage-kinds rafeling,scheurvorming --models all \
    --output models/provincie-utrecht/forecast_model_multitask.joblib
```

## E. GBOR export — no geometry

`240226 Excel Textuur Scheuren PU 2026.xlsx` is a GBOR asset list: one row per
wegvakonderdeel with attributes and `Jaar laatste onderhoud`, but **no
geometry**, so none of the spatial joins can run on it. `predict_gbor.py` looks
the joined features up per wegvakonderdeel from the province reference table
via the BGT guid in the inspection export, and takes the maintenance year from
the GBOR file, falling back to `Jaar van aanleg` where it is 0 or empty.

```bash
uv run python scripts/predict_gbor.py \
    "data/provincie-utrecht/240226 Excel Textuur Scheuren PU 2026.xlsx" \
    models/provincie-utrecht/forecast_model_2p.joblib --as-of 2026 \
    --score-divisor 1 --clip-min 0 --clip-max 3 \
    --output outputs/provincie-utrecht/predictions_gbor_rafeling.csv
```

`--score-divisor 1 --clip-min 0 --clip-max 3` keeps the output on the 0–3
damage scale. The `/20` + `clip(1,9)` defaults map every segment to 1 for these
curves.

Coverage is limited by the guid lookup: 3 364 of 4 910 rows get a prediction.
All 91 `Oprit - afrit` rows and ~26% of `Rijstrook` are absent from the
inspection export.

### A whole run on the GBOR vintage

`predict_gbor.py` answers one question — what does the curve read for these
assets — and answers it off the 2-parameter inference path. To put the GBOR
vintage through the *whole* pipeline instead, treat the export as an overlay on
the contract tables rather than as a source:

```bash
uv run python scripts/build_gbor_tables.py --client provincie-utrecht \
    --outputs-root outputs-gbor2026
```

It changes two things and leaves the macro factors, the geometry and the damage
history as `build_tables.py` produced them:

* **the anchor** — `Jaar laatste onderhoud` (to 2025, against 2023 in the
  inspection export), falling back to `Jaar van aanleg`, recorded in
  `maintenance_year_source` as `maintenance` or `construction`;
* **the scope** — only wegvakken the export still lists.

The result is contract-valid, so every later step runs unchanged against
`--outputs-root` / `--outputs-dir`. Measured on the 2026 export: 4 910 rows ->
3 339 BGT guids with a usable anchor -> 3 336 segments, 866 anchors moved,
and 16 363 of 18 174 in-scope inspections surviving the new anchor (the rest
describe a surface that has since been replaced).

**The bundle must be trained from the same tables**, or the forecast carries
the new anchors and the model the old ones. `build_curves_province.py
--from-tables` is what reads them — it also skips the 8 GB BGT read:

```bash
uv run python scripts/build_curves_province.py --from-tables outputs-gbor2026 \
    --damage-kind rafeling --reanchor-splits \
    --output outputs-gbor2026/provincie-utrecht/curves_2p_rafeling.parquet

uv run python scripts/train.py \
    outputs-gbor2026/provincie-utrecht/curves_2p_rafeling.parquet \
    --models all --keep-flat-curves \
    --reference outputs-gbor2026/provincie-utrecht/reference.parquet \
    --output models/provincie-utrecht-gbor2026/forecast_model_2p_rafeling.joblib
```

`--reanchor-splits` here and `--reanchor` (the default) in
`export_predictions.py` are the same rule on the two sides of the fit, and the
README's warning applies in both directions: set one without the other and
every age moves silently.

**The GBOR export carries no damage observation**, so it cannot be the truth
for an evaluation. `run_benchmark.py --outputs-dir outputs-gbor2026` scores
against the inspection record as always; what the overlay changes is which
wegvakken are in the panel and where their age axis starts.

---

## Choosing a regressor

`--models` takes a registry name, a comma-separated subset, or `all`. Every
model is fit on the same train/test split so the MSEs are comparable; the best
is saved to `--output`, and `--save-all` writes each one beside it as
`<stem>_<model><suffix>`.

```
random_forest (default)   extra_trees   gradient_boosting   hist_gradient_boosting
linear   ridge   lasso   knn   mlp   multitask_mlp
```

`extra_trees` has won every score-model sweep. `multitask_mlp` — a
hand-written hard-parameter-sharing net with a shared trunk and per-task
branches — won the June province multi-task curve sweep, which is why it is
still in the registry.

## Conventions worth knowing

* **The regression target is `p1 + exp(p2·x)`, 2 parameters.** An older
  3-parameter variant (`p1 + exp(p3·(x - p2))`) existed and was removed;
  bundles pickled while it existed still unpickle but are rejected on load by
  `curves.require_2p` rather than having their three coefficients silently read
  as two. **`exp_decay_3p` is not that variant coming back**: nothing regresses
  onto three coefficients. `p3` is solved at *inference* from a measured
  inspection, so every bundle stays 2p and the model's output is unchanged.
* **`x = 0` is the maintenance date**, not the first inspection.
* **The exponential is unbounded, the damage score is not.** Both
  `evaluation.py` and the delivery path clip the evaluated curve to `[0, 3]`.
  Without it a steep segment reaches six figures within a few years and MAE
  measures the overflow, not the model. Clipping cannot move a value across a
  threshold inside the scale, so recall and precision are unaffected.
* **Damage kinds vs CROW dimensions.** `--damage-kinds rafeling,scheurvorming`
  are different *kinds* of damage. `--damage-kinds omvang,ernst` are the two
  *dimensions* of one kind. `train_multitask.py` accepts whatever `p1_<kind>`
  columns the parquet holds and does not validate against a fixed list.
* **Magic constants are flags.** `--as-of` (2025), `--score-divisor` (20),
  `--clip-min/max` (1/9), `--damage-threshold` (1.66). Defaults reproduce the
  original hardcoded behaviour; the damage scale itself is in `constants.py`.
* **The column vocabulary has one home.** `ID_COL`, `AGE_COL`, `SCORE_COL` and
  the maintenance-year column are defined in `schema.py` and re-exported where
  they were before; they used to be re-declared in six places.

## Known gaps

* **`tree_density` is built but never used.** It is in both contract tables and
  costs a buffered spatial join on every build, but it is not in
  `features.BASE_NUMERICAL_COLS`, so no model sees it. Either feed it to the
  feature spec and measure what it buys, or drop it from the contract and skip
  the join.
* **The province tables need rebuilding.** The old `outputs/reference.parquet`
  predates the contract: it held 59 261 rows for 10 033 segments — one row per
  segment-*inspection* — and had no `maintenance_year_source`. It now fails
  `validate_reference`. `build_tables.py --client provincie-utrecht` produces
  the deduplicated one (most recent inspection per segment); any province
  numbers produced from the old table should be regenerated.

## Tests

```bash
uv run pytest           # 211 tests, no data required
```

They cover the logic that is not obvious from reading it: the contract and its
validators, the re-anchoring date arithmetic, the ernst/omvang split, the curve
clip and its threshold invariance, the delivery calibration gate, the GBOR guid
lookup, the shared CLI helpers, and — since the dashboard stopped carrying a
copy of them — the forecast path's clipping and p3 calibration
(`test_forecast.py`) and the run-cutting behind it (`test_series.py`). They are self-checks, not a full pipeline
harness — the pipeline itself is verified by running it.

## Notebooks

Read-only records of findings. No pipeline logic lives here.

| Notebook | What it is | Stored outputs |
| --- | --- | --- |
| `01_paper_plots` | The `exp_decay` shape, drawn from synthetic data. No client data, no package import. | kept |
| `02_evaluation` | Single-task predicted curve vs fitted curve, per horizon. Config-driven. | stripped |
| `06_multitask_evaluation` | The same shape for the multi-output bundle, plus the multi- vs single-task A/B. | stripped |
| `10_crow_benchmark` | AsfaltAI against the CROW vervalmodellen. Generated by `_build_10.py`. | none |

`02` and `06` need a trained bundle and its features parquet — set the paths in
the CONFIG cell. Their outputs are stripped deliberately: the per-segment curve
overlays title each subplot with a wegvak identifier, so a committed run leaks
client asset IDs through the plot images even though the notebook text is clean.
**Re-strip before committing a run** (see below).

Eight earlier notebooks were removed in the open-source cleanup: exploration and
feature-exploration scratchpads, two archived notebooks whose modules
(`grid_target`, `gradient_analysis`) no longer exist, and the gemeente/wegdelen
notebooks whose findings now live in research tracks B--E above. All of them
carried unscrubbed client data and imported the pre-rename `pu_roads` package.

## Open-source readiness

The repo is MIT licensed (`LICENSE`). Client data is kept out of it by three
separate mechanisms, because `.gitignore` alone has already proven insufficient.

**1. Ignored paths.** `data/`, `models/`, `outputs*/` and `.claude/` are
gitignored. The `outputs*/` glob matters: a run that writes `outputs-gbor2026/`
is covered without touching the ignore file. `.claude/` matters because agent
worktrees under it hold *full copies of the repo*, including notebook outputs
that were never scrubbed.

**2. Stripped notebook outputs.** Client identifiers leak through notebook
outputs in two ways, and the second is easy to miss:

* **Text outputs** — a `df.head()` prints BGT IDs, wegvak GUIDs, RD coordinates
  and polygon geometry straight into the stored JSON.
* **Images** — the per-segment curve overlays in `02` and `06` title each
  subplot with a segment identifier. The notebook *text* scans clean; the IDs
  are pixels inside a base64 PNG. Grep will not find them.

So scrub by stripping outputs, not by grepping for identifiers:

```bash
# strip every stored output before committing a notebook run
uv run jupyter nbconvert --clear-output --inplace notebooks/*.ipynb
```

**3. A data-free test suite.** `uv run pytest` runs on synthetic fixtures that
satisfy `roadwear.schema`, so CI needs none of the real layers and the repo
needs no sample data committed to stay testable.

**4. A single-commit history.** The pre-release history is gone. Earlier
commits stored notebook outputs containing BGT identifiers, RD coordinates and
wegvak GUIDs, and deleting a file does not remove it from the commits before
the deletion. The repo was therefore re-rooted on one commit, and the old
objects pruned. There is nothing to recover from history, by design.

### Re-verifying the scrub

Both checks should stay silent. Run them before any release.

```bash
# nothing identifying in the working tree
git grep -nE '[GP]0?[0-9]{3,4}\.[0-9a-f]{6,}'

# nothing identifying anywhere in the object store, history included
git rev-list --objects --all | awk '{print $1}' | sort -u |
  while read o; do
    [ "$(git cat-file -t "$o")" = blob ] && git cat-file -p "$o"
  done | grep -nE '[GP]0?[0-9]{3,4}\.[0-9a-f]{6,}'
```

The CROW deklaagtype and wegtype tables are hardcoded in
`roadwear.benchmark.mapping` and are shared across clients, not per-client. The
confirmation sheets they were derived from carried per-client segment counts
and are deliberately not in the repo; `frequency_table` regenerates one from a
client's own data when a wegbeheerder needs to confirm a mapping.
