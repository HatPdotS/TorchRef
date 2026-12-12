"""Twinning as part of the observation model: scalers whose prediction is twin-mixed.

A two-domain twin adds the domains' intensities, ``I_obs(h) = (1 - a) I(h) + a I(T h)``,
after each domain's scale, anisotropy and bulk solvent and before any likelihood. The
scalers here apply that mixture as the last step of their forward pass, so everything
that reads the scaled model -- the losses, the R-factors, the scale fit, the maps -- sees
the twinned prediction. Only rows whose likelihood describes one untwinned structure
factor need a twinned form of their own; they say so through
:attr:`~torchref.refinement.targets.xray.base.XrayTarget.supports_twinning`.

The scaled output stays complex: its modulus is the root of the mixed intensity and its
phase that of domain 1, which maps and written MTZ files take as the model phase.
:meth:`_TwinMixin.untwinned` returns the per-domain scaled structure factors, which the
twinned ML rows and the twin-fraction estimator need.

:meth:`_TwinMixin.convert` changes a scaler's class in place rather than copying it:
targets and loss states already hold the scaler object, and converting it keeps all of
them pointing at the twinned one. :func:`prepare_twinned_data` makes the matching change
to the data: it masks reflections whose mate is unmeasured and closes the free set.
"""

import torch

from torchref.base.reciprocal.twinning import (
    TwinIndex,
    build_twin_index,
    close_free_set,
    parse_twin_law,
    twin_mix,
)

from .collection_scaler import CollectionScaler
from .scaler import Scaler

__all__ = ["TwinScaler", "CollectionTwinScaler", "prepare_twinned_data"]


class _TwinMixin:
    """Twin mixture on top of a scaler's ``forward``; see the module docstring."""

    #: Floor, relative to each row's mean intensity, added to both intensities in the
    #: amplitude ratio of :meth:`_twin`, so the ratio is finite and differentiable at
    #: ``F = 0``. The predicted intensity is off by a relative ``1e-6 <I> / I(h)``:
    #: 1e-5 for a reflection at a tenth of the mean.
    _REL_FLOOR = 1e-6

    twin_law = None
    twin_fraction = 0.0

    @classmethod
    def convert(cls, scaler):
        """Turn ``scaler`` into this twin scaler **in place**; follow with
        :meth:`set_twin` before the next forward pass.

        Parameters
        ----------
        scaler : Scaler or CollectionScaler
            A scaler of this class's untwinned base, initialized or not.

        Returns
        -------
        The same object, now an instance of ``cls``.
        """
        base = cls.__mro__[2]
        if not isinstance(scaler, base):
            raise TypeError(
                f"{cls.__name__} converts a {base.__name__}, got {type(scaler).__name__}"
            )
        scaler.__class__ = cls
        return scaler

    def set_twin(self, twin_law: str, twin_fraction: float = 0.0) -> TwinIndex:
        """Build the twin-mate index on the scaler's data and set the fraction.

        Parameters
        ----------
        twin_law : str
            Reciprocal-space law, e.g. ``'-h,-k,l'``; see
            :func:`~torchref.base.reciprocal.twinning.parse_twin_law`.
        twin_fraction : float, optional
            ``a`` in ``[0, 0.5]``. Default 0, the identity.

        Returns
        -------
        TwinIndex
            The index. Reflections whose mate is not measured (``~found``) are predicted
            untwinned here; the caller masks them out of the targets.

        Warnings
        --------
        The index is tied to the data's ``hkl`` as it is now. Filtering the data
        afterwards invalidates it; call this again.
        """
        data = self._data
        idx = build_twin_index(data.hkl, parse_twin_law(twin_law), data.spacegroup)
        self.register_buffer("twin_index", idx.index, persistent=False)
        self.register_buffer("twin_found", idx.found, persistent=False)
        self.twin_law = twin_law
        self.set_twin_fraction(twin_fraction)
        return idx

    def set_twin_fraction(self, twin_fraction: float) -> None:
        """Set ``a``, a plain float in ``[0, 0.5]`` and never an optimiser parameter:
        fitted by gradient it is biased toward 0.5 (see
        :mod:`torchref.refinement.model_error_estimation.twin_fraction`)."""
        if not 0.0 <= float(twin_fraction) <= 0.5:
            raise ValueError(f"twin_fraction must lie in [0, 0.5], got {twin_fraction}")
        self.twin_fraction = float(twin_fraction)

    def _twin(self, F: torch.Tensor) -> torch.Tensor:
        """``F`` rescaled so that ``|F|**2`` is the twin-mixed intensity; phase kept."""
        if getattr(self, "twin_index", None) is None:
            raise RuntimeError(
                f"{type(self).__name__}: call set_twin() before forward()"
            )
        if F.shape[-1] != len(self.twin_index):
            raise ValueError(
                f"a twin scaler needs the full reflection list ({len(self.twin_index)} "
                f"rows), got {F.shape[-1]}: the mixture gathers each reflection's mate"
            )
        I = (F * F.conj()).real if F.is_complex() else F * F
        floor = self._REL_FLOOR * I.detach().mean(dim=-1, keepdim=True)
        mixed = twin_mix(I, self.twin_index, self.twin_fraction)
        return F * torch.sqrt((mixed + floor) / (I + floor))

    def forward(self, fcalc: torch.Tensor, f_sol_override=None) -> torch.Tensor:
        """The base scaler's output, twin-mixed (see :meth:`_twin`)."""
        return self._twin(super().forward(fcalc, f_sol_override=f_sol_override))

    def untwinned(self, fcalc: torch.Tensor, f_sol_override=None) -> torch.Tensor:
        """The base scaler's output: each domain's scaled structure factor."""
        return super().forward(fcalc, f_sol_override=f_sol_override)

    def state_dict(self, destination=None, prefix="", keep_vars=False):
        """The base state plus ``twin_law`` and ``twin_fraction``; the index is rebuilt
        from the data on load."""
        state = super().state_dict(
            destination=destination, prefix=prefix, keep_vars=keep_vars
        )
        state[prefix + "twin_law"] = self.twin_law
        state[prefix + "twin_fraction"] = self.twin_fraction
        return state

    def load_state_dict(self, state_dict, strict=True):
        """Load the base state, then rebuild the twin from the saved law and fraction."""
        law = state_dict.pop("twin_law", None)
        fraction = state_dict.pop("twin_fraction", 0.0)
        result = super().load_state_dict(state_dict, strict=strict)
        if law is not None:
            self.set_twin(law, fraction)
        return result


class TwinScaler(_TwinMixin, Scaler):
    """A :class:`~torchref.scaling.scaler.Scaler` whose prediction is twin-mixed.

    Build it with :meth:`convert` from an initialized scaler (or with ``TwinScaler(...)``
    followed by :meth:`set_twin` once the data are set). ``forward`` requires the full
    reflection list.
    """


class CollectionTwinScaler(_TwinMixin, CollectionScaler):
    """A :class:`~torchref.scaling.collection_scaler.CollectionScaler` whose every
    dataset's prediction is twin-mixed.

    The order is the physical one: a timepoint's model is a *coherent* mixture of states
    (structure factors add within one unit cell), :meth:`forward_mixed` squares it after
    scaling, and the twin mixture of the two *incoherent* domains comes last.
    """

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


def prepare_twinned_data(data, index: TwinIndex, close_free: bool = True) -> int:
    """Mask the reflections a twin scaler cannot predict and close the free set.

    Parameters
    ----------
    data : ReflectionData
        Data on the reflection list ``index`` was built for. **Mutated**: gains
        ``masks["twin_mate"]`` (False where the mate is unmeasured) and, with
        ``close_free``, new ``rfree_flags`` (1 work, 0 free).
    index : TwinIndex
        From :meth:`_TwinMixin.set_twin`.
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
