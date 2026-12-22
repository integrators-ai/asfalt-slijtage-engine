"""National and regional layers: the inputs that are the same for every client.

    [national layers]  ->  [client adapter]  ->  [reference + inspections]  ->  [training, inference]
     ^^^^ this package ^^^^

BGT geometry, AHN elevation, Fileradar traffic intensity and the tree assets
cover the whole region, so no client owns them and no client-specific code
belongs here. They live under ``data/_shared/`` and every adapter reads them
through ``attach_macro_factors`` below.

Each ``layers.<name>`` module holds both the reader and the join for one layer,
because the two are only ever used together.
"""

import hashlib
from pathlib import Path
from typing import Literal

import geopandas as gpd

from roadwear.layers.ahn import find_ahn_files, match_ahn_to_bgt
from roadwear.layers.intensity import (
    load_intensity,
    match_intensity_to_bgt_interp,
    match_intensity_to_bgt_sjoin,
)
from roadwear.layers.trees import load_trees_data, match_trees_to_bgt

# Layout under data/_shared/. Shared because they are regional, not because
# they happen to be big.
BGT_DIR = "BGT"
BGT_FILENAMES = (
    "bgt_overbruggingsdeel.gml",
    "bgt_wegdeel.gml",
    "bgt_weginrichtingselement.gml",
)
AHN_DIR = "AHN"

# The Fileradar export was delivered by the gemeente but covers the whole
# region, so it is the default for every client. The legacy file was delivered
# by the province and is province-coverage only — a second client asking for
# ``legacy`` will get a mostly-empty join, which is why adapters declare which
# sources they accept.
INTENSITY_FILES = {
    "fileradar": "Fileradar_AI_Intensiteiten_Werkdag.geojson",
    "legacy": "Intensiteiten_beide_richtingen_weekdag.json",
}

# Per-source default join method: sjoin_nearest for the dense Fileradar
# coverage, bilinear-interp griddata for the sparse legacy file.
INTENSITY_DEFAULT_METHOD = {"fileradar": "sjoin", "legacy": "interp"}

# Province-owned tree assets. Regional in the sense that both clients read the
# same file, but its COVERAGE is not regional: city street trees are in no file
# we have, so tree_density is a severe undercount inside the municipality.
# Treat it as a layer with a known hole rather than as one client's asset.
TREES_FILE = "Assetdata_Bomen.json"


def bgt_paths(shared_dir: Path) -> list[Path]:
    return [shared_dir / BGT_DIR / name for name in BGT_FILENAMES]


def attach_macro_factors(
    segments: gpd.GeoDataFrame,
    shared_dir: Path,
    intensity_source: str = "fileradar",
    intensity_method: Literal["auto", "sjoin", "interp"] = "auto",
) -> tuple[gpd.GeoDataFrame, tuple[str, ...]]:
    """Join every national layer onto an already-geometried segment frame.

    This is the whole of ``[national layers] -> [client adapter]``: an adapter
    turns its client's export into rows with a geometry, hands them here, and
    gets the macro factors back. Returns the frame and the intensity column
    names, which vary by source and must be threaded into the feature spec —
    ``detect_intensity_cols`` refuses a frame that mixes the two vocabularies.

    BGT is deliberately not joined here. An adapter either carries its own BGT
    geometry (gemeente) or matches its inspection rows onto the BGT set itself
    (province); those are different enough that forcing one shape would help
    neither.
    """
    intensity_path = shared_dir / INTENSITY_FILES[intensity_source]
    intensity, intensity_cols = load_intensity(intensity_source, intensity_path)
    method = (
        INTENSITY_DEFAULT_METHOD[intensity_source]
        if intensity_method == "auto"
        else intensity_method
    )
    if method == "sjoin":
        segments = match_intensity_to_bgt_sjoin(
            intensity, segments, target_cols=intensity_cols
        )
    else:
        segments = match_intensity_to_bgt_interp(
            intensity, segments, target_cols=intensity_cols
        )
    print(f"  intensity: {intensity_source} (method={method}) -> {list(intensity_cols)}")

    segments = match_ahn_to_bgt(segments, find_ahn_files(shared_dir / AHN_DIR))
    print(f"  AHN matched: {(segments['ahn_max'] != 0).sum()}/{len(segments)}")

    segments = match_trees_to_bgt(segments, load_trees_data(shared_dir / TREES_FILE))
    return segments, intensity_cols


# --- which vintage of the shared layers a build saw -------------------------

def shared_fingerprint(shared_dir: Path, intensity_source: str) -> dict[str, str]:
    """A short version id per shared layer, for the build's provenance.

    The point of recording it is blast radius. A client's own export changes
    and one client's tables go stale; a shared layer changes and *every*
    client's macro factors do, because they were all joined from the same file.
    Without a version per layer there is no way to tell which tables predate a
    swapped AHN tile set, so the only safe answer is to rebuild everything.

    ponytail: hashed over each file's name and SIZE, not its content. The AHN
    set alone is tens of GB and nobody waits for that on every build. This
    catches a replaced, added or removed layer file, which is how these
    directories actually change. It does NOT catch an in-place edit that keeps
    the byte count — hash the content here if a layer ever starts being patched
    rather than re-delivered.
    """
    groups = {
        "bgt": bgt_paths(shared_dir),
        "ahn": sorted((shared_dir / AHN_DIR).glob("*.tif"))
        if (shared_dir / AHN_DIR).is_dir()
        else [],
        "intensity": [shared_dir / INTENSITY_FILES[intensity_source]],
        "trees": [shared_dir / TREES_FILE],
    }
    out: dict[str, str] = {}
    for name, paths in groups.items():
        present = [p for p in paths if p.exists()]
        if not present:
            out[name] = "absent"
            continue
        h = hashlib.sha256()
        for path in sorted(present):
            h.update(path.name.encode())
            h.update(str(path.stat().st_size).encode())
        out[name] = h.hexdigest()[:12]
    # The intensity source is a real choice, not a vintage: a model trained on
    # one cannot be applied to a reference built from the other. Name it.
    out["intensity_source"] = intensity_source
    return out


__all__ = [
    "AHN_DIR",
    "BGT_DIR",
    "BGT_FILENAMES",
    "INTENSITY_DEFAULT_METHOD",
    "INTENSITY_FILES",
    "TREES_FILE",
    "attach_macro_factors",
    "bgt_paths",
    "shared_fingerprint",
]
