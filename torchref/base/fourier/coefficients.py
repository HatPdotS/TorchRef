"""Map coefficients from observed amplitudes and a model.

The one place map coefficients are formed, for real-space maps
(:class:`torchref.maps.map.Map`) and for the FWT/DELFWT columns an MTZ carries:
unweighted 2Fo-Fc and Fo-Fc (:func:`map_coefficients`), and the sigma_A-weighted
2mFo-DFc and mFo-DFc (:func:`weighted_map_coefficients`) with their figure of merit
(:func:`figure_of_merit`).
"""

from typing import Optional, Tuple

import torch

__all__ = ["figure_of_merit", "map_coefficients", "weighted_map_coefficients"]


def map_coefficients(
    fobs: torch.Tensor,
    fcalc: torch.Tensor,
    observed: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Unweighted ``2Fo-Fc`` and ``Fo-Fc`` coefficients on the model phases.

    ``2Fo-Fc = (2 Fo - |Fc|) exp(i phi_c)`` and ``Fo-Fc = (Fo - |Fc|) exp(i phi_c)``,
    both signed: where ``2 Fo < |Fc|`` the 2Fo-Fc coefficient points opposite to
    the model phase, which an amplitude/phase pair must carry as a 180° flip.
    These are the m = 1, D = 1 forms, not likelihood-weighted 2mFo-DFc maps.

    Parameters
    ----------
    fobs : torch.Tensor
        Observed amplitudes, shape (N,).
    fcalc : torch.Tensor
        Complex model structure factors on the same scale, shape (N,).
    observed : torch.Tensor, optional
        Boolean (N,), reflections with a usable measurement. Unobserved ones are
        NaN in both coefficients -- missing, not filled -- so a reflection past
        the resolution cut, where ``fcalc`` is unrefined or aliased, contributes
        nothing to a map. Callers that sum the coefficients must drop NaN rows.
        Default: all observed.

    Returns
    -------
    two_fo_fc, fo_fc : torch.Tensor
        Complex coefficients, shape (N,).
    """
    fcalc_amp = fcalc.abs()
    phase = torch.exp(1j * torch.angle(fcalc))
    fobs = fobs.to(fcalc_amp)
    two_fo_fc = (2.0 * fobs - fcalc_amp) * phase
    fo_fc = (fobs - fcalc_amp) * phase
    if observed is not None:
        observed = observed.to(device=fcalc.device, dtype=torch.bool)
        missing = torch.full_like(two_fo_fc, complex(float("nan"), float("nan")))
        two_fo_fc = torch.where(observed, two_fo_fc, missing)
        fo_fc = torch.where(observed, fo_fc, missing)
    return two_fo_fc, fo_fc


def figure_of_merit(
    fobs: torch.Tensor,
    fcalc_amplitude: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    epsilon: torch.Tensor,
    centric: torch.Tensor,
) -> torch.Tensor:
    """Expected cosine of the phase error, ``m``, under the sigma_A likelihood.

    With ``X = 2 Fo alpha |Fc| / (epsilon beta)``, ``m = I1(X) / I0(X)`` for acentric
    and ``m = tanh(X / 2)`` for centric reflections (Read, 1986). The Bessel ratio is
    taken from the exponentially scaled ``i1e / i0e``, which stays finite in float32
    where ``I0`` and ``I1`` themselves overflow.

    Parameters
    ----------
    fobs : torch.Tensor
        Observed amplitudes, shape (N,).
    fcalc_amplitude : torch.Tensor
        Scaled model amplitudes ``|Fc|`` on ``fobs``'s scale, shape (N,).
    alpha, beta, epsilon : torch.Tensor
        Per-reflection Luzzati coupling, complex model-error variance and
        multiplicity, shape (N,) each, as in
        :class:`~torchref.refinement.model_error_estimation.sigma_a.SigmaAEstimate`.
    centric : torch.Tensor
        Boolean (N,).

    Returns
    -------
    torch.Tensor
        Figure of merit in ``[0, 1]``, shape (N,).
    """
    x = 2.0 * fobs * alpha * fcalc_amplitude / (epsilon * beta)
    # The two scaled Bessel functions round separately, so their ratio can land an ulp
    # above 1 where it tends to 1.
    acentric = (torch.special.i1e(x) / torch.special.i0e(x)).clamp(max=1.0)
    return torch.where(centric.to(torch.bool), torch.tanh(x / 2.0), acentric)


def weighted_map_coefficients(
    fobs: torch.Tensor,
    fcalc: torch.Tensor,
    fom: torch.Tensor,
    d: torch.Tensor,
    centric: torch.Tensor,
    observed: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """sigma_A-weighted ``2mFo-DFc`` and ``mFo-DFc`` coefficients on the model phases.

    ``2mFo-DFc`` is ``2 m Fo - D |Fc|`` for acentric and ``m Fo`` for centric
    reflections (Read, 1986). ``mFo-DFc`` is that coefficient less ``D |Fc|``, so its
    acentric terms are ``2 (m Fo - D |Fc|)`` (the cctbx convention): both maps then
    estimate density on one scale, and their difference is the model's ``DFc`` map.

    Parameters
    ----------
    fobs : torch.Tensor
        Observed amplitudes, shape (N,).
    fcalc : torch.Tensor
        Complex scaled model structure factors on ``fobs``'s scale, shape (N,).
    fom : torch.Tensor
        Figure of merit ``m``, shape (N,); see :func:`figure_of_merit`.
    d : torch.Tensor
        Luzzati coupling ``D`` (sigma_A's ``alpha``), shape (N,).
    centric : torch.Tensor
        Boolean (N,).
    observed : torch.Tensor, optional
        Boolean (N,), reflections with a usable measurement; the others are NaN in
        both coefficients, as in :func:`map_coefficients`. Default: all observed.

    Returns
    -------
    two_m_fo_d_fc, m_fo_d_fc : torch.Tensor
        Complex coefficients, shape (N,).
    """
    fcalc_amp = fcalc.abs()
    phase = torch.exp(1j * torch.angle(fcalc))
    m_fo = fom.to(fcalc_amp) * fobs.to(fcalc_amp)
    d_fc = d.to(fcalc_amp) * fcalc_amp
    centric = centric.to(device=fcalc.device, dtype=torch.bool)
    two_m = torch.where(centric, m_fo, 2.0 * m_fo - d_fc)
    two_m_fo_d_fc = two_m * phase
    m_fo_d_fc = (two_m - d_fc) * phase
    if observed is not None:
        observed = observed.to(device=fcalc.device, dtype=torch.bool)
        missing = torch.full_like(two_m_fo_d_fc, complex(float("nan"), float("nan")))
        two_m_fo_d_fc = torch.where(observed, two_m_fo_d_fc, missing)
        m_fo_d_fc = torch.where(observed, m_fo_d_fc, missing)
    return two_m_fo_d_fc, m_fo_d_fc
