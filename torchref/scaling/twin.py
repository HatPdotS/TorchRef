"""Twinning as part of the observation model: scalers whose prediction is twin-mixed.

A two-domain twin adds the domains' intensities, ``I_obs(h) = (1 - a) I(h) + a I(T h)``,
after each domain's scale, anisotropy and bulk solvent and before any likelihood. The
scalers here apply that mixture as the last step of their forward pass, so everything
that reads the scaled model -- the losses, the R-factors, the scale fit, the maps -- sees
the twinned prediction. Only rows whose likelihood describes one untwinned structure
factor need a twinned form of their own; they say so through
:attr:`~torchref.refinement.targets.xray.base.XrayTarget.supports_twinning`.

The scaled output stays complex: its modulus is the root of the mixed intensity and its
phase that of domain 1, which maps and written MTZ files take as the model phase. The
per-domain scaled structure factors stay available (:meth:`TwinScaler.untwinned`,
:meth:`CollectionTwinScaler.untwinned_mixed`) for the twinned ML rows and the
twin-fraction estimate.

A twin law belongs to a scaler for life: twinning a refinement means building one of
these in place of its scaler, never altering the one it has. The scaler is the only holder of
the law and the fraction. :func:`prepare_twinned_data` makes the matching change to the
data: it masks reflections whose mate is unmeasured and closes the free set.
"""

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from torchref._logging import get_logger
from torchref.base.reciprocal.twinning import (
    TwinIndex,
    build_twin_index,
    close_free_set,
    parse_twin_law,
    twin_structure_factors,
)

from .collection_scaler import CollectionScaler
from .scaler import Scaler

if TYPE_CHECKING:
    from torchref.io import ReflectionData
    from torchref.io.datasets.collection import DatasetCollection
    from torchref.model import Model
    from torchref.model.model_collection import ModelCollection
    from torchref.refinement.model_error_estimation.twin_fraction import (
        TwinFractionEstimate,
    )

log = get_logger(__name__)

__all__ = [
    "TwinScaler",
    "CollectionTwinScaler",
    "prepare_twinned_data",
]


class _TwinMixin:
    """The twin law, its mate index and the fraction, on top of a scaler's own state."""

    def _init_twin(self, twin_law: str, twin_fraction: float) -> None:
        """Index the twin mates on the scaler's data; ``ValueError`` if refused."""
        self.twin_fraction = twin_fraction
        data = self._data
        try:
            mates = build_twin_index(
                data.hkl, parse_twin_law(twin_law), data.spacegroup
            )
        except ValueError as err:
            raise ValueError(
                f"cannot twin these data with {twin_law!r}: {err}"
            ) from err
        self._twin_law = twin_law
        self.register_buffer("twin_index", mates.index, persistent=False)
        self.register_buffer("twin_found", mates.found, persistent=False)

    @property
    def twin_law(self) -> str:
        """The reciprocal-space law this scaler was built with."""
        return self._twin_law

    @property
    def twin_mates(self) -> TwinIndex:
        """Each reflection's mate row and whether it was measured. Reflections without a
        measured mate are predicted untwinned: mask them (:func:`prepare_twinned_data`).
        """
        return TwinIndex(self.twin_index, self.twin_found)

    @property
    def twin_fraction(self) -> float:
        """``a`` in ``[0, 0.5]``; assigning a value outside raises ``ValueError``.

        A plain float and never an optimiser parameter: fitted by gradient it is biased
        toward 0.5 (see
        :mod:`torchref.refinement.model_error_estimation.twin_fraction`).
        """
        return self._twin_fraction

    @twin_fraction.setter
    def twin_fraction(self, value: float) -> None:
        if not 0.0 <= float(value) <= 0.5:
            raise ValueError(f"twin_fraction must lie in [0, 0.5], got {value}")
        self._twin_fraction = float(value)

    def _twin(self, F: torch.Tensor) -> torch.Tensor:
        return twin_structure_factors(F, self.twin_index, self.twin_fraction)

    def _twin_observations(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(I_obs, I_calc, work mask)`` for the estimate, ``I_calc`` untwinned."""
        raise NotImplementedError

    def refine_twin_fraction(self) -> "TwinFractionEstimate":
        """Re-estimate the twin fraction from the work-set intensities and apply it.

        Uses :func:`~torchref.refinement.model_error_estimation.twin_fraction.estimate_twin_fraction`
        on the **untwinned** prediction at the current coordinates and scale: a profile
        over ``a`` with a free slope and intercept per dataset and resolution shell, not
        a gradient step of an x-ray target, which is biased toward 0.5 by model error
        (see that module). Amplitude-only data are squared.

        Returns
        -------
        TwinFractionEstimate
            The estimate, also logged, and applied unless it sets
            ``alternative_setting``: such data need reindexing, no fraction describes
            them, and the one in use is kept.
        """
        from torchref.refinement.model_error_estimation.twin_fraction import (
            estimate_twin_fraction,
        )

        with torch.no_grad():
            I_obs, I_calc, mask = self._twin_observations()
            est = estimate_twin_fraction(
                I_obs,
                I_calc,
                self.twin_index,
                mask & torch.isfinite(I_obs) & self.twin_found,
                4.0 * self._s_half_sq,
            )
        if est.alternative_setting:
            log.warning(f"Twin fraction kept at {self.twin_fraction:.4f}")
            return est
        self.twin_fraction = est.twin_fraction
        log.info(
            f"Twin fraction estimate: {est.twin_fraction:.4f} +- {est.stderr:.4f} "
            f"({est.n_reflections} work reflections)"
        )
        return est

    def state_dict(self, destination=None, prefix="", keep_vars=False):
        """The base state plus ``twin_law`` and ``twin_fraction``; the mate index
        follows from the law and the data and is not saved."""
        state = super().state_dict(
            destination=destination, prefix=prefix, keep_vars=keep_vars
        )
        state[prefix + "twin_law"] = self.twin_law
        state[prefix + "twin_fraction"] = self.twin_fraction
        return state

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing, unexpected, errors
    ):
        """Restore the saved fraction with the base state; another law is an error.

        The per-module hook rather than ``load_state_dict``, which torch calls only on
        the module a state is loaded into: a refinement's checkpoint reaches its scaler
        through here.
        """
        law = state_dict.pop(prefix + "twin_law", None)
        fraction = state_dict.pop(prefix + "twin_fraction", None)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing, unexpected, errors
        )
        if law == self.twin_law:
            self.twin_fraction = fraction
        elif law is not None:
            errors.append(
                f"the state has twin law {law!r}, this scaler was built with "
                f"{self.twin_law!r}"
            )


class TwinScaler(_TwinMixin, Scaler):
    """A :class:`~torchref.scaling.scaler.Scaler` whose prediction is twin-mixed.

    Built and used like its base, with ``initialize()`` before the first forward pass,
    except that ``model`` and ``data`` are required and ``forward`` takes the full
    reflection list only.

    Parameters
    ----------
    model, data, nbins, n_iso_coeff, device
        As for :class:`~torchref.scaling.scaler.Scaler`.
    twin_law : str
        Reciprocal-space law, e.g. ``'-h,-k,l'``; see
        :func:`~torchref.base.reciprocal.twinning.parse_twin_law`. Fixed for the life of
        the scaler.
    twin_fraction : float, optional
        ``a`` in ``[0, 0.5]``. Default 0, the identity.

    Raises
    ------
    ValueError
        If the law is malformed, no two-domain twin law or a symmetry of the data, if
        the reflection list cannot be twinned, or if the fraction is outside ``[0, 0.5]``.

    Warnings
    --------
    The mate index belongs to ``data.hkl`` as it is at construction. Masking reflections
    is fine; after reindexing or dropping rows build a new scaler.
    """

    def __init__(
        self,
        model: "Model",
        data: "ReflectionData",
        nbins: int = 20,
        n_iso_coeff: int = 6,
        device: Optional[torch.device] = None,
        *,
        twin_law: str,
        twin_fraction: float = 0.0,
    ):
        """See the class docstring."""
        super().__init__(
            model, data, nbins=nbins, n_iso_coeff=n_iso_coeff, device=device
        )
        self._init_twin(twin_law, twin_fraction)

    def forward(self, fcalc: torch.Tensor, f_sol_override=None) -> torch.Tensor:
        """The base scaler's output, twin-mixed; see
        :func:`~torchref.base.reciprocal.twinning.twin_structure_factors`."""
        return self._twin(super().forward(fcalc, f_sol_override=f_sol_override))

    def untwinned(self, fcalc: torch.Tensor, f_sol_override=None) -> torch.Tensor:
        """The base scaler's output: each domain's scaled structure factor."""
        return super().forward(fcalc, f_sol_override=f_sol_override)

    def _twin_observations(self):
        sub = self._data.work
        fcalc = self._data.structure_factors(self.model, recalc=True)
        I_calc = self.untwinned(fcalc).abs() ** 2
        observed = sub.I if sub.I is not None else sub.F**2
        I_obs = torch.full_like(I_calc, float("nan"))
        I_obs[sub.indices] = observed.to(I_calc.dtype)
        return I_obs, I_calc, torch.isfinite(I_obs)


class CollectionTwinScaler(_TwinMixin, CollectionScaler):
    """A :class:`~torchref.scaling.collection_scaler.CollectionScaler` whose every
    dataset's prediction is twin-mixed.

    The order is the physical one: a timepoint's model is a *coherent* mixture of states
    (structure factors add within one unit cell), :meth:`forward_mixed` squares it after
    scaling, and the twin mixture of the two *incoherent* domains comes last.

    Parameters
    ----------
    dataset_collection, model_collection, nbins, device
        As for :class:`~torchref.scaling.collection_scaler.CollectionScaler`. One mate
        index serves every dataset: the collection holds one shared reflection list.
    twin_law, twin_fraction
        As for :class:`TwinScaler`, with the same refusals.
    """

    def __init__(
        self,
        dataset_collection: "DatasetCollection",
        model_collection: "ModelCollection",
        nbins: int = 20,
        device: Optional[torch.device] = None,
        *,
        twin_law: str,
        twin_fraction: float = 0.0,
    ):
        """See the class docstring."""
        super().__init__(
            dataset_collection, model_collection, nbins=nbins, device=device
        )
        self._init_twin(twin_law, twin_fraction)

    def forward(self, fcalc: torch.Tensor, f_sol_override=None) -> torch.Tensor:
        """The base scaler's output, twin-mixed; see :meth:`TwinScaler.forward`."""
        return self._twin(super().forward(fcalc, f_sol_override=f_sol_override))

    def forward_mixed(
        self, fcalc: torch.Tensor, fractions: torch.Tensor
    ) -> torch.Tensor:
        """:meth:`CollectionScaler.forward_mixed`, twin-mixed."""
        return self._twin(super().forward_mixed(fcalc, fractions))

    def untwinned_mixed(
        self, fcalc: torch.Tensor, fractions: torch.Tensor
    ) -> torch.Tensor:
        """:meth:`CollectionScaler.forward_mixed` without the twin mixture."""
        return super().forward_mixed(fcalc, fractions)

    def forward_batched(self, *args, **kwargs):
        """Refused: the batch rows carry derivatives in the fractions (the two-moment
        row), which the nonlinear twin mixture does not pass through."""
        raise NotImplementedError(
            "forward_batched is not defined for a twinned collection; the two-moment row "
            "does not support twinning"
        )

    def _twin_observations(self):
        dc, mc = self._dataset_collection, self._model_collection
        keys = list(dc.keys())
        I_calc = torch.stack(
            [
                self.untwinned_mixed(
                    dc[k].structure_factors(mc[k], recalc=True), mc[k].fractions
                ).abs()
                ** 2
                for k in keys
            ]
        )
        has_I = all(dc[k].I is not None for k in keys)
        I_obs = dc.stack_I_obs(keys) if has_I else dc.stack_F_obs(keys) ** 2
        return I_obs.to(I_calc.dtype), I_calc, dc.stack_masks(keys, use_set="work")


def prepare_twinned_data(data, index: TwinIndex, close_free: bool = True) -> int:
    """Mask the reflections a twin scaler cannot predict and close the free set.

    Parameters
    ----------
    data : ReflectionData
        Data on the reflection list ``index`` was built for. **Mutated**: gains
        ``masks["twin_mate"]`` (False where the mate is unmeasured) and, with
        ``close_free``, new ``rfree_flags`` (1 work, 0 free).
    index : TwinIndex
        The scaler's ``twin_mates``.
    close_free : bool, optional
        Move each work reflection whose mate is free into the free set, so that no free
        reflection is predicted from a working one. Default True.

    Returns
    -------
    int
        Number of work reflections moved to the free set.
    """
    data.masks["twin_mate"] = index.found
    flags = data.rfree_flags
    if not close_free or flags is None:
        return 0
    free = flags == 0
    moved = close_free_set(free, index.index, index.found) & ~free & (flags == 1)
    data.rfree_flags = torch.where(moved, torch.zeros_like(flags), flags)
    return int(moved.sum())
