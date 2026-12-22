"""X-ray targets: one class per selectable ``--xray-mode``.

The taxonomy and the name-to-class registry are in :mod:`._specs`; the construction entry
point is :func:`.factory.create_xray_target`.
"""

from .base import XrayTarget
from .factory import create_xray_target
from .least_squares import LeastSquaresXrayTarget, UnitWeightK1XrayTarget
from .ml import MLXrayTarget
from .ml_full import MLFullXrayTarget
from .ml_intensity import MLIntensityTwinXrayTarget, MLIntensityXrayTarget
from .ml_noalpha import MLNoAlphaXrayTarget
from .nll import NLLXrayTarget
from .nll_beta import NLLBetaXrayTarget
from .observable import IntensityObservableMixin, NLLIntensityXrayTarget
from .sigma_a import AlphaCentredMixin, SigmaALossInputs, SigmaAXrayTarget

__all__ = [
    "XrayTarget",
    # the shared sigma_A machinery
    "SigmaAXrayTarget",
    "SigmaALossInputs",
    "AlphaCentredMixin",
    "IntensityObservableMixin",
    "NLLIntensityXrayTarget",
    "MLIntensityXrayTarget",
    "MLIntensityTwinXrayTarget",
    # the five selectable amplitude likelihood rows
    "NLLXrayTarget",
    "NLLBetaXrayTarget",
    "MLXrayTarget",
    "MLNoAlphaXrayTarget",
    "MLFullXrayTarget",
    # least squares
    "LeastSquaresXrayTarget",
    "UnitWeightK1XrayTarget",
    "create_xray_target",
]
