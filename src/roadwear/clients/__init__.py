"""Client adapters: the only place a client's vocabulary is allowed to exist.

    [national layers]  ->  [client adapter]  ->  [reference + inspections]  ->  [training, inference]
                            ^^^^ this package ^^^^

Everything on the left is regional and generic. Everything on the right is
modelling code that never learns which client it is looking at. An adapter is
the hinge: it reads one client's raw export, maps that client's attribute
vocabulary onto IMBOR codes, calls ``layers.attach_macro_factors`` for the
national inputs, and returns the two tables in ``roadwear.schema``.

## Adding a client

Write ``roadwear/clients/<slug>.py`` with:

    SLUG                  str, matching the module name with dashes
    NAME                  str, how the client is written in output
    RAW                   dict of logical name -> filename under data/<slug>/
    INTENSITY_SOURCES     tuple of accepted national intensity sources
    DESIGN_LIFE_YEARS     IMBOR verhardingstype -> years, for the delivery schema
    build_tables(client_dir, shared_dir, intensity_source)
        -> (reference, inspections | None)

then add it to ``CLIENTS`` below. Nothing else in the package changes.

Both tables come out of one call because the expensive part — joining the
national layers onto the client's segments — is shared between them, and for
the province that join reads 8 GB of BGT and every AHN raster. Doing it twice
to satisfy a tidier interface would cost half an hour per build.

The second return is ``None`` for a client with no inspection history; that
client is inference-only until it gets one. Both tables must pass
``schema.validate_*`` — ``scripts/build_tables.py`` checks, so a half-finished
adapter fails at build time naming the column it forgot.
"""

from importlib import import_module
from pathlib import Path
from types import ModuleType

SHARED_DIR = "_shared"

CLIENTS: dict[str, str] = {
    "gemeente-utrecht": "roadwear.clients.gemeente_utrecht",
    "provincie-utrecht": "roadwear.clients.provincie_utrecht",
}

# What load_client guarantees is present. A new adapter that forgets one of
# these fails here, with its name, instead of three steps downstream.
_REQUIRED_ATTRS = (
    "SLUG",
    "NAME",
    "RAW",
    "INTENSITY_SOURCES",
    "DESIGN_LIFE_YEARS",
    "build_tables",
)


def load_client(slug: str) -> ModuleType:
    """Import a client adapter by slug and check it satisfies the interface."""
    if slug not in CLIENTS:
        raise KeyError(
            f"Unknown client {slug!r}. Known: {', '.join(sorted(CLIENTS))}. "
            "Add a new one under roadwear/clients/ — see this module's docstring."
        )
    module = import_module(CLIENTS[slug])
    missing = [a for a in _REQUIRED_ATTRS if not hasattr(module, a)]
    if missing:
        raise AttributeError(
            f"Client adapter {CLIENTS[slug]} is missing: {', '.join(missing)}."
        )
    return module


def client_dir(data_dir: Path, slug: str) -> Path:
    """Where one client's raw export lives: ``data/<slug>/``."""
    return Path(data_dir) / slug


def shared_dir(data_dir: Path) -> Path:
    """Where the national layers live: ``data/_shared/``."""
    return Path(data_dir) / SHARED_DIR


def outputs_dir(root: Path, slug: str) -> Path:
    """Where one client's built tables and predictions go."""
    return Path(root) / slug


def models_dir(root: Path, slug: str) -> Path:
    """Where one client's trained bundles go."""
    return Path(root) / slug


def check_raw_inputs(module: ModuleType, directory: Path) -> list[Path]:
    """Return the adapter's raw inputs that are not on disk.

    Called before a build so a missing export is named up front rather than
    surfacing as a FileNotFoundError forty minutes into an AHN join.
    """
    return [directory / name for name in module.RAW.values() if not (directory / name).exists()]


__all__ = [
    "CLIENTS",
    "SHARED_DIR",
    "check_raw_inputs",
    "client_dir",
    "load_client",
    "models_dir",
    "outputs_dir",
    "shared_dir",
]
