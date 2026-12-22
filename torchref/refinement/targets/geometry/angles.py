import numpy as np
import torch
from typing import TYPE_CHECKING, Dict

from torchref.base.targets.angle import angle_math
from torchref.utils.stats import (
    VERBOSITY_DEBUG,
    VERBOSITY_DETAILED,
    VERBOSITY_STANDARD,
    StatEntry,
    stat,
)

from .base import GeometryTarget

if TYPE_CHECKING:
    from torchref.model.model import Model


def _angle_nll(xyz: torch.Tensor, group: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Summed angle NLL of one restraint group, whose references and sigmas are stored
    in degrees; the math layer works in radians."""
    deg2rad = float(torch.pi / 180.0)
    return angle_math(
        xyz,
        group["indices"],
        group["references"] * deg2rad,
        group["sigmas"] * deg2rad,
    )


class AngleTarget(GeometryTarget):
    """
    Angle restraint target (Gaussian NLL).

    NLL = 0.5 * ((θ - θ₀) / σ)² + log(σ) + 0.5 * log(2π)
    """

    name: str = "geometry/angle"

    def __init__(self, model: "Model" = None):
        super().__init__(model)

    def forward(self) -> torch.Tensor:
        """Summed angle NLL; 0.0 when the model has no angle restraints."""
        xyz = self.model.xyz()
        a = self._restraint_group("angle", "all")
        if a is None:
            return xyz.new_zeros(())
        return _angle_nll(xyz, a)

    def stats(self) -> Dict[str, StatEntry]:
        """Get angle restraint statistics; ``{}`` when there are no angles."""
        if self._restraint_group("angle", "all") is None:
            return {}
        deviations_rad, sigmas_rad = self.restraints.angle_deviations(self.model.xyz())

        # Convert to degrees for reporting
        deviations_deg = deviations_rad * (180.0 / np.pi)
        sigmas_deg = sigmas_rad * (180.0 / np.pi)
        z_scores = deviations_rad / sigmas_rad
        loss = self.forward()

        return {
            "loss": stat(loss.item(), VERBOSITY_STANDARD),
            "n": stat(len(deviations_rad), VERBOSITY_DEBUG),
            "rms_delta": stat(
                torch.sqrt((deviations_deg**2).mean()).item(), VERBOSITY_DETAILED
            ),
            "rms_z": stat(torch.sqrt((z_scores**2).mean()).item(), VERBOSITY_DETAILED),
            "mean_sigma": stat(sigmas_deg.mean().item(), VERBOSITY_DEBUG),
        }
