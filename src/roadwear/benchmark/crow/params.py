"""The CROW 2002 rafeling constants, one frozen record per deklaagtype.

Numbers are transcribed from the CROW 2002 parametric decay study and are not
fitted here. They are the benchmark's entire prior: everything else in this
package is arithmetic on top of them.
"""

from dataclasses import dataclass

# Maintenance guideline per wegtype group: the rafeling share at which the
# surface is considered at end of life. Keyed on the two groups the guideline
# distinguishes -- higher order roads (wegtype 1-2) are held to a stricter
# matig limit than lower order ones (wegtype 3-7). The ernstig limit is the
# same for both, and in practice it is the one that binds: see model.py.
GUIDELINES: dict[str, tuple[float, float]] = {
    "1-2": (0.30, 0.05),
    "3-7": (0.50, 0.05),
}


@dataclass(frozen=True)
class CrowParams:
    """Decay parameters for one deklaagtype.

    ``k1 < k2 < k3`` are the stone-loss thresholds that cut the (sigma = 1)
    normal surface distribution into geen / licht / matig / ernstig.

    ``Q`` is the limit value the median stone loss approaches. It is None for
    the one type with a linear model, where loss is unbounded.
    """

    name: str
    k1: float
    k2: float
    k3: float
    Q: float | None
    lambda_bar: float
    s2_lambda: float
    t_k_before_1991: float
    t_k_from_1991: float
    linear: bool = False

    def t_k_for(self, construction_year: int | None = None) -> float:
        """Rafeling-free years after construction.

        Only zoab distinguishes the two eras -- the 1991 change in mix design
        bought two extra rafeling-free years. For every other type the two
        values are equal, so the argument is inert and may be omitted. None is
        read as "modern", which is the safe default for the types where the
        distinction does not exist.
        """
        if construction_year is None or construction_year >= 1991:
            return self.t_k_from_1991
        return self.t_k_before_1991

    def gamma_shape_scale(self) -> tuple[float, float]:
        """Gamma(shape, scale) for the spread of lambda between wegvakken.

        Method-of-moments on the reported mean and variance of lambda.
        """
        shape = self.lambda_bar**2 / self.s2_lambda
        scale = self.s2_lambda / self.lambda_bar
        return shape, scale


PARAMS: dict[str, CrowParams] = {
    # zoab is the only type whose rafeling-free period depends on when the
    # wegvak was built.
    "zoab": CrowParams(
        name="zoab",
        k1=3.74,
        k2=4.89,
        k3=5.43,
        Q=4.41,
        lambda_bar=0.220,
        s2_lambda=0.166,
        t_k_before_1991=1.0,
        t_k_from_1991=3.0,
    ),
    # dab's limit value Q = 1.52 sits BELOW its first threshold k1 = 1.96, so
    # the median never crosses into licht. The long-run split is 67% geen,
    # 31% licht, 1.3% matig, ~0% ernstig -- no guideline is ever reached and
    # remaining_life returns None for every age. This is a property of the
    # published constants, not a bug; see test_crow_model.py.
    "dab": CrowParams(
        name="dab",
        k1=1.96,
        k2=3.67,
        k3=4.26,
        Q=1.52,
        lambda_bar=0.160,
        s2_lambda=0.00221,
        t_k_before_1991=0.0,
        t_k_from_1991=0.0,
    ),
    # sma is the exception: a linear median with no limit value, so it is the
    # only type whose stone loss grows without bound and the only one where
    # the matig arm of the guideline can bind (k3 - k2 = 0.84 puts its peak
    # matig share at 32.6%, just over the 30% limit for wegtype group 1-2).
    "sma": CrowParams(
        name="sma",
        k1=2.65,
        k2=4.14,
        k3=4.98,
        Q=None,
        lambda_bar=0.234,
        s2_lambda=0.0396,
        t_k_before_1991=4.0,
        t_k_from_1991=4.0,
        linear=True,
    ),
    "emu": CrowParams(
        name="emu",
        k1=3.62,
        k2=5.14,
        k3=5.74,
        Q=4.22,
        lambda_bar=0.454,
        s2_lambda=0.00123,
        t_k_before_1991=0.0,
        t_k_from_1991=0.0,
    ),
    # ob's reported variance is fifteen times its squared mean, which puts the
    # Gamma shape at 0.067: the between-wegvak spread of lambda is so wide
    # that the population median (0.00008) is four thousand times below the
    # mean. For this type especially, population_lambda() is the right handle
    # for an uninspected wegvak, not lambda_bar.
    "ob": CrowParams(
        name="ob",
        k1=1.64,
        k2=2.93,
        k3=3.59,
        Q=2.79,
        lambda_bar=0.312,
        s2_lambda=1.460,
        t_k_before_1991=5.0,
        t_k_from_1991=5.0,
    ),
}


__all__ = ["GUIDELINES", "PARAMS", "CrowParams"]
