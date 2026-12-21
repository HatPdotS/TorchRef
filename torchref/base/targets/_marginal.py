"""Dispatch policy for the marginal X-ray likelihood (``ml_full`` and ``ml_i``).

Both targets integrate the model-error density of the error-free amplitude ``t`` against a
Gaussian measurement error on ``t`` (``obs_power=1``, ``ml_full``) or on ``t**2``
(``obs_power=2``, ``ml_i``). The fused kernels return the NLL together with its gradients
for ``Fc`` and ``Sigma`` from one pass; the portable rows are the eager math of
:mod:`~torchref.base.targets.xray_ml_full` and
:mod:`~torchref.base.targets.xray_ml_intensity`.

Two tables, because the likelihoods do not all want the same kernels:

* :data:`MARGINAL_BACKENDS` -- the three without a closed form: acentric ``ml_full`` and
  both parities of ``ml_i``.
* :data:`CENTRIC_AMPLITUDE_BACKENDS` -- centric ``ml_full``, which has an exact closed form.
  Only MPS replaces it, because ``log_ndtr`` runs on the CPU there.

Every row takes ``(obs, sigma, Fc, Sigma, obs_power, centric, n_quad, n_sigma)``. The fused
kernels are first-order only; under ``create_graph=True`` they raise, and
:func:`torchref.utils.use_portable` selects the eager row, which composes to any order.
"""

from __future__ import annotations

import torch

from torchref.utils.backends import Backend, BackendTable, run_or_degrade, select

_THIS = "torchref.base.targets._marginal"
_METAL = "torchref.base.targets.mps.xray_ml"
_RUST = "torchref.base.targets.native_xray_ml"

#: Argument positions carrying the device/dtype contract: ``obs, sigma, Fc, Sigma``.
_TENSOR_ARGS = (0, 1, 2, 3)
_F32 = (torch.float32,)  # dtype-ok: backend capability declaration, not an allocation


def _triton_marginal(obs, sigma, Fc, Sigma, obs_power, centric, n_quad, n_sigma):
    """The Triton kernel, imported on call: its module needs ``triton`` to import, and the
    row has to resolve on hosts without it."""
    from .triton.xray_ml import marginal_xray_nll_triton

    return marginal_xray_nll_triton(
        obs, sigma, Fc, Sigma, obs_power, centric, n_quad, n_sigma
    )


def _portable_quadrature(obs, sigma, Fc, Sigma, obs_power, centric, n_quad, n_sigma):
    """Eager quadrature; acentric ``ml_full`` compiles under ``TORCHREF_COMPILE_TARGETS``."""
    if obs_power == 1:
        from .xray_ml_full import _acentric_nll_portable

        return _acentric_nll_portable(obs, sigma, Fc, Sigma, n_quad, n_sigma)
    from .xray_ml_intensity import _intensity_nll_portable

    return _intensity_nll_portable(obs, sigma, Fc, Sigma, centric, n_quad, n_sigma)


def _centric_closed_form(obs, sigma, Fc, Sigma, obs_power, centric, n_quad, n_sigma):
    """Closed form of centric ``ml_full``; the quadrature arguments do not apply."""
    from .xray_ml_full import _centric_nll_closed_form

    return _centric_nll_closed_form(obs, sigma, Fc, Sigma)


_METAL_ROW = Backend(
    name="mps_metal",
    kernel=(_METAL, "marginal_xray_nll_mps", "marginal_xray_nll_mps"),
    device="mps",
    dtypes=_F32,
    probes=_TENSOR_ARGS,
    probe=(_METAL, "why_unavailable"),
    expect_available="mps",
    # The kernels write freshly allocated outputs only, so a failed launch leaves nothing
    # for the fallback to count twice.
    on_failure="degrade",
    second_order=False,
)

MARGINAL_BACKENDS = BackendTable(
    name="marginal X-ray likelihood",
    backends=(
        _METAL_ROW,
        Backend(
            name="cuda_triton",
            kernel=(_THIS, "_triton_marginal", "_triton_marginal"),
            device="cuda",
            dtypes=_F32,
            probes=_TENSOR_ARGS,
            probe=("torchref.base.targets._dispatch", "why_unavailable"),
            expect_available="cuda",
            on_failure="degrade",
            second_order=False,
        ),
        Backend(
            name="cpu_rust",
            kernel=(_RUST, "marginal_xray_nll_native", "marginal_xray_nll_native"),
            device="cpu",
            dtypes=_F32,
            probes=_TENSOR_ARGS,
            # An installed torchref-kernels that predates the entry point is a reason here,
            # like a missing package: the eager row runs, slower, with no error.
            probe=(_RUST, "why_unavailable"),
            expect_available="native",
            # As for the CPU splat: the probe covers a missing or old build, so a throw
            # from a kernel that loaded is a bug.
            on_failure="raise",
            second_order=False,
        ),
        Backend(
            name="portable",
            kernel=(_THIS, "_portable_quadrature", "_portable_quadrature"),
            expect_available="always",
            on_failure="raise",
            second_order=True,
        ),
    ),
)

CENTRIC_AMPLITUDE_BACKENDS = BackendTable(
    name="centric amplitude likelihood",
    backends=(
        _METAL_ROW,
        Backend(
            name="closed_form",
            kernel=(_THIS, "_centric_closed_form", "_centric_closed_form"),
            expect_available="always",
            on_failure="raise",
            second_order=True,
        ),
    ),
)


def marginal_nll(
    obs: torch.Tensor,
    sigma: torch.Tensor,
    Fc: torch.Tensor,
    Sigma: torch.Tensor,
    *,
    obs_power: int,
    centric: bool,
    n_quad: int,
    n_sigma: float,
) -> torch.Tensor:
    """Compute the per-reflection marginal NLL of one parity on the selected backend.

    Parameters
    ----------
    obs : torch.Tensor
        Observed amplitudes (``obs_power=1``) or intensities (``obs_power=2``), shape (N,).
    sigma : torch.Tensor
        Standard uncertainties of ``obs``, shape (N,), positive, same units.
    Fc : torch.Tensor
        Mean amplitude of the model density, shape (N,), non-negative for ``obs_power=2``.
        Differentiable.
    Sigma : torch.Tensor
        Model-error variance ``epsilon * beta_model``, shape (N,), positive.
        Differentiable.
    obs_power : {1, 2}
        Power of the error-free amplitude that ``obs`` measures.
    centric : bool
        Whether these are centric reflections (folded normal) or acentric (Rice).
    n_quad : int
        Gauss-Legendre nodes.
    n_sigma : float
        Window half-width in standard deviations.

    Returns
    -------
    torch.Tensor
        Shape (N,). A reflection with a NaN input gives NaN, on every backend.

    Raises
    ------
    RuntimeError
        On a ``create_graph=True`` backward through a fused kernel.
    """
    table = (
        CENTRIC_AMPLITUDE_BACKENDS if obs_power == 1 and centric else MARGINAL_BACKENDS
    )
    # The kernels return no gradient for the observation and do not broadcast; both are
    # properties of a call rather than of a backend, so they pin the portable row here.
    portable = (
        obs.requires_grad
        or sigma.requires_grad
        or not (obs.shape == sigma.shape == Fc.shape == Sigma.shape)
    )
    backend = select(table, (obs, sigma, Fc, Sigma), force_portable=portable or None)
    if backend is not table.base:
        # The NLL is even in Fc and the kernels evaluate only the non-negative branch.
        Fc = torch.abs(Fc)
    return run_or_degrade(
        table,
        backend,
        False,
        obs,
        sigma,
        Fc,
        Sigma,
        int(obs_power),
        bool(centric),
        int(n_quad),
        float(n_sigma),
    )
