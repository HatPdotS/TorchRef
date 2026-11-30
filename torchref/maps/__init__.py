"""
Maps module for torchref.

Provides classes for computing and writing crystallographic electron density maps, and
water picking from them.

Classes and functions
---------------------
Map
    Base class for 2Fo-Fc, Fcalc and the sigma_A-weighted 2mFo-DFc and mFo-DFc maps.
DifferenceMap
    Isomorphous difference map from two datasets.
pick_waters, WaterPickingRules, WaterPicks
    Water oxygens from a model's mFo-DFc map, the free reflections left out
    (:mod:`torchref.maps.water_picking`); ``ModelFT.solvate`` adds them to a model.

The peak search and the symmetry-aware site distances behind the picker are not
re-exported; import them from :mod:`torchref.maps.peaks`.
"""

from torchref.maps.map import Map
from torchref.maps.difference_map import DifferenceMap
from torchref.maps.water_picking import WaterPickingRules, WaterPicks, pick_waters

__all__ = ["Map", "DifferenceMap", "WaterPickingRules", "WaterPicks", "pick_waters"]
