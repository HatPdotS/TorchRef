"""
Force Field Target for Molecular Dynamics Energy Calculations.

Experimental / unstable API: this module lives under
``torchref.experimental`` and may change without notice.  It is a
TorchMD-Net scaffold that has not been validated for production
refinement.

This module provides a target that computes molecular energy using
TorchMD-Net neural network potentials for crystallographic refinement.
"""

from typing import TYPE_CHECKING, Dict, Optional
import torch
from torch import nn

from torchref._logging import get_logger
from torchref.model.context import atom_set
from torchref.refinement.targets.base import ModelTarget
from torchref.utils.caching import IdentityKey
from torchref.utils.stats import (
    VERBOSITY_DEBUG,
    VERBOSITY_DETAILED,
    VERBOSITY_STANDARD,
    StatEntry,
    stat,
)

if TYPE_CHECKING:
    from torchref.model.model import Model

log = get_logger(__name__)


class ForceFieldTarget(ModelTarget):
    """
    Force field energy target using TorchMD-Net ML potentials.

    Computes molecular energy from atomic coordinates using a pre-trained
    neural network potential. Returns energy as a differentiable tensor
    suitable for gradient-based refinement.

    .. warning::

        Experimental and unvalidated. This target is a TorchMD-Net
        scaffold and has not been benchmarked for refinement use.

    Parameters
    ----------
    model : Model, optional
        Reference to the Model object. Should include hydrogens for accurate
        energies (load with ``hydrogens="keep"`` or ``"add"``); a hydrogen-less model is
        not rejected, only flagged via a warning.
    model_path : str, optional
        Path to TorchMD-Net checkpoint file (.ckpt).
    cutoff : float, optional
        Intended interaction cutoff distance in Angstroms. Default is 5.0.
        Currently stored as a buffer but NOT forwarded to the underlying
        potential, so it has no effect on the computed energy yet.
    normalize_by_atoms : bool, optional
        If True, return energy per atom. Default is True.

    Examples
    --------
    >>> from torchref.model import Model
    >>> from torchref.experimental.targets import ForceFieldTarget
    >>>
    >>> # Load model WITH hydrogens
    >>> model = Model(hydrogens="add")
    >>> model.load_pdb('structure_with_H.pdb')
    >>>
    >>> # Create force field target
    >>> ff_target = ForceFieldTarget(
    ...     model=model,
    ...     model_path='path/to/torchmdnet.ckpt',
    ... )
    >>>
    >>> # Get energy (per atom by default, since normalize_by_atoms=True)
    >>> energy_per_atom = ff_target()

    Notes
    -----
    Requires torchmd-net package: pip install torchmd-net

    Pre-trained models available at:
    https://github.com/torchmd/torchmd-net/tree/main/examples
    """

    name: str = "forcefield"

    def __init__(
        self,
        model: "Model" = None,
        model_path: str = None,
        cutoff: float = 5.0,
        normalize_by_atoms: bool = True,
    ):
        super().__init__(model=model)

        # Store configuration
        self._model_path = model_path
        self._normalize_by_atoms = normalize_by_atoms

        # Register cutoff as buffer for state_dict compatibility
        self.register_buffer("_cutoff", torch.tensor(cutoff))

        # Neural network potential (lazy initialization)
        self._nn_potential = None

    def _ensure_nn_potential(self) -> None:
        """Initialize the TorchMD-Net model on first use."""
        if self._nn_potential is not None:
            return

        # Validate model path
        if self._model_path is None:
            raise ValueError(
                "model_path is required. Provide path to a TorchMD-Net checkpoint (.ckpt).\n"
                "Pre-trained models: https://github.com/torchmd/torchmd-net/tree/main/examples"
            )

        # Import TorchMD-Net
        try:
            from torchmdnet.models.model import load_model
        except ImportError:
            raise ImportError(
                "ForceFieldTarget requires torchmd-net package.\n"
                "Install with: pip install torchref[forcefield]\n"
                "Pre-trained models: https://github.com/torchmd/torchmd-net/tree/main/examples"
            ) from None

        # Load model
        self._nn_potential = load_model(self._model_path)

        # Move to same device as atomic model
        if self.model is not None:
            try:
                device = next(self.model.parameters()).device
                self._nn_potential = self._nn_potential.to(device)
            except StopIteration:
                pass  # Model has no parameters yet

    def _validate_hydrogens(self) -> None:
        """Warn if model appears to lack hydrogens."""
        if self.model is None:
            return

        # Check if any hydrogen atoms present
        Z = self.model.Z
        has_hydrogens = (Z == 1).any().item()

        if not has_hydrogens:
            log.warning(
                "Model appears to have no hydrogen atoms. "
                "TorchMD-Net typically requires all-atom structures. "
                "Load with Model(hydrogens='add') if hydrogens are needed."
            )

    def forward(self) -> torch.Tensor:
        """
        Compute force field energy for current model coordinates.

        Returns
        -------
        torch.Tensor
            Scalar energy tensor with gradient support.
        """
        # Ensure neural network is loaded
        self._ensure_nn_potential()

        # Validate once per atom set: a model that gained or lost atoms is rechecked.
        validated = getattr(self, "_validated_key", None)
        if validated is None or not validated.matches(atom_set(self.model)):
            self._validate_hydrogens()
            self._validated_key = IdentityKey(atom_set(self.model))

        # Get coordinates and atomic numbers
        xyz = self.model.xyz()  # Shape: (n_atoms, 3)
        Z = self.model.Z        # Shape: (n_atoms,)

        # Ensure Z is long tensor
        # dtype-ok: TorchMD-Net expects a LongTensor Z; external library contract
        if Z.dtype != torch.long:
            Z = Z.long()

        # Create batch tensor (single structure = all zeros)
        batch = torch.zeros(len(Z), dtype=torch.long, device=xyz.device)  # dtype-ok: batch index tensor for TorchMD-Net graph scatter; PyTorch requires int64

        # Compute energy via TorchMD-Net
        # Returns (energy, forces) or just energy depending on model config
        result = self._nn_potential(Z, xyz, batch)

        if isinstance(result, tuple):
            energy = result[0]
        else:
            energy = result

        # Ensure scalar
        if energy.dim() > 0:
            energy = energy.sum()

        # Normalize by number of atoms if requested
        if self._normalize_by_atoms:
            energy = energy / len(Z)

        return energy

    def stats(self) -> Dict[str, StatEntry]:
        """
        Get statistics for this target.

        Returns
        -------
        dict
            Dictionary with StatEntry values.
        """
        with torch.no_grad():
            energy = self.forward().item()

        n_atoms = len(self.model.Z) if self.model is not None else 0

        return {
            "loss": stat(energy, VERBOSITY_STANDARD),
            "n_atoms": stat(n_atoms, VERBOSITY_DEBUG),
            "model_path": stat(str(self._model_path), VERBOSITY_DETAILED),
        }
