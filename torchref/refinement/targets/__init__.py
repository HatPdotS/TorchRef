"""
Refinement target functions for crystallographic structure refinement.

This module provides target (loss) functions for X-ray, geometry, and ADP restraints.
"""

from .adp import (
    ADPLocalityTarget,
    ADPSigdTarget,
    ADPSimilarityTarget,
    ADPTarget,
    RigidBondTarget,
)
from .base import (
    DataTarget,
    ModelTarget,
    Target,
    gaussian_nll,
)
from .collection import (
    COLLECTION_XRAY_TARGETS,
    CollectionDifferenceIntensityTarget,
    CollectionDifferenceSigmaDTarget,
    CollectionDifferenceTarget,
    CollectionMLTarget,
    CollectionMLTwinTarget,
    CollectionTwoMomentIntensityTarget,
    MultiModelADPTarget,
    MultiModelGeometryTarget,
)
from .combined import (
    TotalADPTarget,
    TotalGeometryTarget,
)
from .dataset_scaling import DatasetScalingTarget
from .geometry import (
    AngleTarget,
    BondTarget,
    ChiralTarget,
    GeometryTarget,
    NonBondedHTarget,
    NonBondedTarget,
    PlanarityTarget,
    RamachandranTarget,
    TorsionTarget,
)
from .similarity import CoordinateSimilarityTarget
from .xray import (
    LeastSquaresXrayTarget,
    MLFullXrayTarget,
    MLIntensityTwinXrayTarget,
    MLIntensityXrayTarget,
    MLNoAlphaXrayTarget,
    MLXrayTarget,
    NLLBetaXrayTarget,
    NLLXrayTarget,
    SigmaAXrayTarget,
    UnitWeightK1XrayTarget,
    XrayTarget,
    create_xray_target,
)

__all__ = [
    "DatasetScalingTarget",
    # Base classes
    "Target",
    "ModelTarget",
    "DataTarget",
    # Utility functions
    "gaussian_nll",
    # X-ray targets
    "XrayTarget",
    "SigmaAXrayTarget",
    "NLLXrayTarget",
    "NLLBetaXrayTarget",
    "MLXrayTarget",
    "MLNoAlphaXrayTarget",
    "MLFullXrayTarget",
    "MLIntensityXrayTarget",
    "MLIntensityTwinXrayTarget",
    "LeastSquaresXrayTarget",
    "UnitWeightK1XrayTarget",
    "create_xray_target",
    # Collection (multi-dataset) targets
    "CollectionDifferenceTarget",
    "CollectionTwoMomentIntensityTarget",
    "CollectionMLTarget",
    "CollectionMLTwinTarget",
    "CollectionDifferenceIntensityTarget",
    "CollectionDifferenceSigmaDTarget",
    "COLLECTION_XRAY_TARGETS",
    "MultiModelGeometryTarget",
    "MultiModelADPTarget",
    # Geometry targets
    "GeometryTarget",
    "BondTarget",
    "AngleTarget",
    "TorsionTarget",
    "PlanarityTarget",
    "ChiralTarget",
    "NonBondedTarget",
    "NonBondedHTarget",
    "RamachandranTarget",
    # ADP targets
    "ADPTarget",
    "ADPSimilarityTarget",
    "RigidBondTarget",
    "ADPSigdTarget",
    "ADPLocalityTarget",
    # Combined targets
    "TotalGeometryTarget",
    "TotalADPTarget",
    # Similarity restraint
    "CoordinateSimilarityTarget",
]
# Force-field, real-space and occupancy-diagnostic
# targets are experimental and live in :mod:`torchref.experimental.targets`.
