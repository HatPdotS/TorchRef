"""
Maps module for torchref.

Provides classes for computing and writing crystallographic electron density maps.

Classes
-------
Map
    Base class for 2Fo-Fc, Fcalc and the sigma_A-weighted 2mFo-DFc and mFo-DFc maps.
DifferenceMap
    Isomorphous difference map from two datasets.

What is done with a map once it exists is not here: peak search and point values are
in :mod:`torchref.base.fourier.peaks`, and picking sites for a model from its maps in
:mod:`torchref.model.picking`.
"""

from torchref.maps.map import Map
from torchref.maps.difference_map import DifferenceMap

__all__ = ["Map", "DifferenceMap"]
