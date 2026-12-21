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

from typing import Optional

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

__all__ = [
    "TwinScaler",
    "CollectionTwinScaler",
    "prepare_twinned_data",
    "validated_twin_index",
]


def _checked_fraction(twin_fraction: float) -> float:
    if not 0.0 <= float(twin_fraction) <= 0.5:
        raise ValueError(f"twin_fraction must lie in [0, 0.5], got {twin_fraction}")
    return float(twin_fraction)


def validated_twin_index(data, twin_law: str, twin_fraction: float = 0.0) -> TwinIndex:
    """Check a twin law and fraction against ``data`` and build the index; changes nothing.

    Parameters
    ----------
    data : ReflectionData
        Supplies ``hkl`` and ``spacegroup``.
    twin_law : str
        Reciprocal-space law, e.g. ``'-h,-k,l'``; see
        :func:`~torchref.base.reciprocal.twinning.parse_twin_law`.
    twin_fraction : float, optional
        Only checked. Default 0.

    Returns
    -------
    TwinIndex
        From :func:`~torchref.base.reciprocal.twinning.build_twin_index`.

    Raises
    ------
    ValueError
        If the law is malformed, no two-domain twin law or a symmetry of the data, if the
        reflection list cannot be twinned, or if the fraction is outside ``[0, 0.5]``.
    """
    _checked_fraction(twin_fraction)
    try:
        return build_twin_index(data.hkl, parse_twin_law(twin_law), data.spacegroup)
    except ValueError as err:
        raise ValueError(f"cannot twin these data with {twin_law!r}: {err}") from err


class _TwinMixin:
    """Twin mixture on top of a scaler's ``forward``; see the module docstring."""

    #: Below this ``|F| / |F_twinned|`` the phase factor of :meth:`_twin` is held constant
    #: in the backward pass. Its derivative grows as ``|F_twinned| / |F|``: a loss of the
    #: modulus alone, where it cancels, would be left with a float32 residue of
    #: ``1e-7 / 1e-3`` at this ratio and of order 1 four decades below.
    _MIN_PHASE_RATIO = 1e-3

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

    def set_twin(
        self,
        twin_law: str,
        twin_fraction: float = 0.0,
        index: Optional[TwinIndex] = None,
    ) -> TwinIndex:
        """Build the twin-mate index on the scaler's data and set the fraction.

        Parameters
        ----------
        twin_law : str
            Reciprocal-space law, e.g. ``'-h,-k,l'``; see
            :func:`~torchref.base.reciprocal.twinning.parse_twin_law`.
        twin_fraction : float, optional
            ``a`` in ``[0, 0.5]``. Default 0, the identity.
        index : TwinIndex, optional
            :func:`validated_twin_index` of this law on the scaler's data, when the
            caller has it already.

        Returns
        -------
        TwinIndex
            The index. Reflections whose mate is not measured (``~found``) are predicted
            untwinned here; the caller masks them out of the targets.

        Raises
        ------
        ValueError
            If the law or the fraction is refused; the scaler is then unchanged.

        Warnings
        --------
        The index is tied to the data's ``hkl`` as it is now. Filtering the data
        afterwards invalidates it; call this again.
        """
        idx = index
        if idx is None:
            idx = validated_twin_index(self._data, twin_law)
        self.set_twin_fraction(twin_fraction)
        self.register_buffer("twin_index", idx.index, persistent=False)
        self.register_buffer("twin_found", idx.found, persistent=False)
        self.twin_law = twin_law
        return idx

    def set_twin_fraction(self, twin_fraction: float) -> None:
        """Set ``a``, a plain float in ``[0, 0.5]`` and never an optimiser parameter:
        fitted by gradient it is biased toward 0.5 (see
        :mod:`torchref.refinement.model_error_estimation.twin_fraction`)."""
        self.twin_fraction = _checked_fraction(twin_fraction)

    def _twin(self, F: torch.Tensor) -> torch.Tensor:
        """The root of the twin-mixed ``|F|**2``, carried on the phase of ``F``.

        ``F`` itself at ``a = 0``. Where ``F = 0`` the domain has no phase and the output
        takes phase 0; its modulus is ``sqrt(a) |F(T h)|``, and the gradient of the
        modulus is finite, 0 in ``F(h)``. Where both domains vanish output and gradient
        are 0.
        """
        if getattr(self, "twin_index", None) is None:
            raise RuntimeError(
                f"{type(self).__name__}: call set_twin() before forward()"
            )
        if F.shape[-1] != len(self.twin_index):
            raise ValueError(
                f"a twin scaler needs the full reflection list ({len(self.twin_index)} "
                f"rows), got {F.shape[-1]}: the mixture gathers each reflection's mate"
            )
        if self.twin_fraction == 0.0:
            return F
        I = (F * F.conj()).real if F.is_complex() else F * F
        mixed = twin_mix(I, self.twin_index, self.twin_fraction)
        # sqrt has no derivative at 0, and torch.where would let its NaN through.
        lit = mixed > 0
        amplitude = torch.sqrt(torch.where(lit, mixed, torch.ones_like(mixed))) * lit

        modulus = F.abs()
        weak = modulus <= self._MIN_PHASE_RATIO * amplitude.detach()
        safe = torch.where(weak, torch.ones_like(modulus), modulus)
        fixed = F.detach() / torch.where(modulus > 0, modulus, 1.0).detach()
        fixed = torch.where(modulus > 0, fixed, torch.ones_like(fixed))
        return amplitude * torch.where(weak, fixed, F / safe)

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

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Restore the saved law and fraction with the base state.

        The per-module hook rather than ``load_state_dict``, which torch calls only on
        the module a state is loaded into: a refinement's checkpoint reaches its scaler
        through here.
        """
        law = state_dict.pop(prefix + "twin_law", None)
        fraction = state_dict.pop(prefix + "twin_fraction", 0.0)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        if law is None:
            return
        if law == self.twin_law:
            self.set_twin_fraction(fraction)
        else:
            self.set_twin(law, fraction)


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
