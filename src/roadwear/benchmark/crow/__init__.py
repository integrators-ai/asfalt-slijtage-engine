"""CROW 2002 parametric rafeling decay, as a benchmark for the learned model.

Pure math: no I/O, no pandas, nothing client-specific. The point of carrying
it is that it is a published, auditable forecast to put the learned model's
output next to -- not that it is expected to win.
"""

from roadwear.benchmark.crow.classes import (
    CODES,
    DEFAULT_ERNSTIG_THRESHOLD,
    class_to_shares,
    shares_to_class,
)
from roadwear.benchmark.crow.model import (
    LAMBDA_BOUNDS,
    SEVERITIES,
    estimate_lambda,
    median,
    population_lambda,
    remaining_life,
    shares,
)
from roadwear.benchmark.crow.params import GUIDELINES, PARAMS, CrowParams

__all__ = [
    "CODES",
    "DEFAULT_ERNSTIG_THRESHOLD",
    "GUIDELINES",
    "LAMBDA_BOUNDS",
    "PARAMS",
    "SEVERITIES",
    "CrowParams",
    "class_to_shares",
    "estimate_lambda",
    "median",
    "population_lambda",
    "remaining_life",
    "shares",
    "shares_to_class",
]
