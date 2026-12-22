"""roadwear — road-damage forecasting. See README.md for the shape of it."""

import importlib
import sys

# --- bundles pickled before the pu_roads -> roadwear rename -----------------
#
# joblib stores the fully-qualified class path, so every .joblib trained before
# the rename names ``pu_roads.training.ModelBundle`` and fails to unpickle with
# ModuleNotFoundError. Those models are long fits and the artefacts they
# produced are published; the package name is not worth retraining over.
#
# Registered at import time rather than inside the two load() methods because
# the alias has to exist before the unpickler runs, and there is no path to an
# unpickle that does not import this package first.
#
# ponytail: alias only, no translation layer. It works because the rename moved
# modules without renaming a class or changing an attribute — curves, features,
# training and score_model all kept their contents. A future rename that really
# moves a pickled class needs a find_class hook, not another line here.
_LEGACY_PACKAGE = "pu_roads"
_ALIASED_MODULES = (
    "curves", "features", "training", "score_model", "models", "multitask_mlp",
)


def _install_legacy_aliases() -> None:
    sys.modules.setdefault(_LEGACY_PACKAGE, sys.modules[__name__])
    for name in _ALIASED_MODULES:
        try:
            module = importlib.import_module(f"{__name__}.{name}")
        except ImportError:  # optional dependency missing; not this shim's problem
            continue
        sys.modules.setdefault(f"{_LEGACY_PACKAGE}.{name}", module)


_install_legacy_aliases()
