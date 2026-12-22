"""The fused marginal-likelihood kernels against the float64 eager reference.

``ml_full`` and ``ml_i`` run one primitive on Metal, Triton or Rust, which returns the NLL
and its gradients for ``Fc`` and ``Sigma``. Each kernel is held to the eager math in
float64, over the regimes a refinement meets and the limits where float32 is most exposed.
A kernel this host cannot run is skipped here; ``test_backend_tables.py`` fails if the host
should have been able to.
"""

import math
import warnings

import numpy as np
import pytest
import torch

import torchref.config as cfg
from torchref.base.targets import _marginal, native_xray_ml
from torchref.base.targets import xray_ml_full as F
from torchref.base.targets import xray_ml_intensity as K
from torchref.utils import native, use_portable
from torchref.utils.backends import TorchRefDegradationWarning, select

pytestmark = pytest.mark.unit

N = 400

KERNELS = [
    pytest.param("cpu_rust", id="rust"),
    pytest.param("mps_metal", marks=pytest.mark.mps, id="metal"),
    pytest.param("cuda_triton", marks=pytest.mark.cuda, id="triton"),
]

#: ``(obs_power, centric)``; ``ml_full`` is 1 and ``ml_i`` is 2.
LIKELIHOODS = [
    pytest.param(1, False, id="ml_full-acentric"),
    pytest.param(1, True, id="ml_full-centric"),
    pytest.param(2, False, id="ml_i-acentric"),
    pytest.param(2, True, id="ml_i-centric"),
]


def _kernel(name):
    """The table row called ``name``, or a skip where this host cannot run it."""
    row = _marginal.MARGINAL_BACKENDS.by_name(name)
    why = row.unavailable()
    if why is not None:
        pytest.skip(why)
    return row


def _evaluate(fn, obs, sigma, Fc, Sigma):
    """``(nll, d/dFc, d/dSigma)`` of ``fn`` as float64 CPU tensors.

    ``Fc`` enters as ``|F_calc|``, which is how the targets pass it and what defines the
    derivative at zero.
    """
    f = Fc.clone().requires_grad_(True)
    s = Sigma.clone().requires_grad_(True)
    nll = fn(obs, sigma, torch.abs(f), s)
    grads = torch.autograd.grad(nll.sum(), (f, s))
    return [t.detach().cpu().double() for t in (nll, *grads)]


def _reference(obs_power, centric, x):
    """The eager likelihood on float64 inputs."""
    if obs_power == 2:
        fn = K.centric_intensity_nll if centric else K.acentric_intensity_nll
    else:
        fn = F.centric_nll if centric else F.acentric_nll
    with use_portable():
        return _evaluate(fn, *x)


def _fused(row, obs_power, centric, x):
    """The kernel of ``row`` on float32 inputs, on the device the row serves."""
    x = [t.to(torch.float32).to(row.device) for t in x]
    kernel = row.resolve(False)

    def fn(*args):
        return kernel(*args, obs_power, centric, F.N_QUAD, F.N_SIGMA)

    return _evaluate(fn, *x)


def _errors(got, ref, Sigma):
    """Largest error of the NLL and of the two gradients, relative above 1.

    The gradients are made dimensionless by the model's own scale, ``sqrt(Sigma)`` for
    ``Fc`` and ``Sigma`` for itself, so one bound serves every data scale.
    """
    out = []
    for g, r, unit in zip(got, ref, (torch.ones_like(Sigma), Sigma.sqrt(), Sigma)):
        assert torch.isfinite(r).all(), "vacuous: the reference itself is not finite"
        assert torch.isfinite(g).all()
        out.append(((g - r).abs() * unit / (1.0 + (r * unit).abs())).max().item())
    return out


def _regime(name, obs_power):
    """``(obs, sigma, Fc, Sigma)`` as float64 tensors holding float32 values."""
    rng = np.random.default_rng(0)
    Sigma = 10 ** rng.uniform(-1, 3, N)
    Fc = np.sqrt(Sigma) * 10 ** rng.uniform(-2, 1.5, N)
    scale = 1.0
    if name == "Fc=0":
        Fc = np.zeros(N)
    if name == "large Bessel argument":
        Sigma = np.full(N, 2.0)
        Fc = 1e3 * (1.0 + 0.01 * rng.normal(size=N))
    true = Fc**2 + Sigma * rng.exponential(1, N)
    unit = np.maximum(true, Sigma)
    if obs_power == 1:
        true, unit = np.sqrt(true), np.sqrt(unit)

    rel = 10 ** rng.uniform(-2, 0, N)
    if name == "noisy":
        rel = 10 ** rng.uniform(0, 1.5, N)
    elif name == "tiny sigma":
        rel = np.full(N, 1e-4)
    elif name == "large Bessel argument":
        rel = np.full(N, 1e-2)
    sigma = unit * rel
    obs = true + sigma * rng.normal(0, 1.2, N)
    if obs_power == 1:
        obs = np.abs(obs)
    if name == "obs=0":
        obs = np.zeros(N)
    elif name == "negative I_obs":
        obs = -unit * rng.uniform(0, 5, N)
    elif name == "small data scale":
        scale = 1e-4
    elif name == "large data scale":
        scale = 1e5
    s_obs = scale**obs_power
    x = (obs * s_obs, sigma * s_obs, Fc * scale, Sigma * scale**2)
    return [torch.tensor(v.astype(np.float32), dtype=torch.float64) for v in x]


REGIMES = [
    "typical",
    "noisy",
    "tiny sigma",
    "obs=0",
    "negative I_obs",
    "Fc=0",
    "large Bessel argument",
    "small data scale",
    "large data scale",
]

#: Bounds on :func:`_errors`: NLL, d/dFc, d/dSigma. The NLL of a sharp measurement carries
#: the float32 spacing of the quadrature nodes, ``t * eps / sigma`` per standard deviation,
#: in the eager float32 math as much as here.
BOUNDS = (1e-5, 5e-5, 1e-4)
TINY_SIGMA_BOUNDS = (1e-3, 5e-5, 1e-4)


@pytest.mark.parametrize("regime", REGIMES)
@pytest.mark.parametrize("obs_power,centric", LIKELIHOODS)
@pytest.mark.parametrize("name", KERNELS)
def test_kernel_matches_the_float64_reference(name, obs_power, centric, regime):
    """NLL and both gradients, in every regime."""
    if regime == "negative I_obs" and obs_power == 1:
        pytest.skip("an amplitude is never negative")
    row = _kernel(name)
    x = _regime(regime, obs_power)
    errors = _errors(
        _fused(row, obs_power, centric, x), _reference(obs_power, centric, x), x[3]
    )
    bounds = TINY_SIGMA_BOUNDS if regime == "tiny sigma" else BOUNDS
    assert all(e < b for e, b in zip(errors, bounds)), (errors, bounds)


@pytest.fixture(scope="module")
def deposited_inputs(sample_structure_pair):
    """What the two targets hand the dispatcher on 1DAW: ``{(obs_power, centric): x}``."""
    from torchref import LBFGSRefinement
    from torchref.refinement.targets.xray.factory import create_xray_target

    ref = LBFGSRefinement(
        data_file=str(sample_structure_pair["reflections"]),
        pdb=str(sample_structure_pair["model"]),
        target_mode="ml",
        device=torch.device("cpu"),
    )
    ref.get_scales()
    seen = {}

    def record(obs, sigma, Fc, Sigma, *, obs_power, centric, **kwargs):
        x = [t.detach().double() for t in (obs, sigma, Fc, Sigma)]
        seen[(obs_power, centric)] = x
        return torch.zeros_like(obs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(F, "marginal_nll", record)
        patch.setattr(K, "marginal_nll", record)
        for mode in ("ml_full", "ml_i"):
            create_xray_target(
                data=ref.reflection_data,
                model=ref.model,
                scaler=ref.scaler,
                mode=mode,
                use_set="work",
            ).residuals()
    return seen


@pytest.mark.parametrize("obs_power,centric", LIKELIHOODS)
@pytest.mark.parametrize("name", KERNELS)
def test_kernel_matches_the_reference_on_deposited_data(
    name, obs_power, centric, deposited_inputs
):
    """1DAW with its own amplitudes, intensities, sigmas and estimated model error."""
    row = _kernel(name)
    x = deposited_inputs[(obs_power, centric)]
    assert x[0].numel() > 100, "vacuous: 1DAW has reflections of both parities"
    errors = _errors(
        _fused(row, obs_power, centric, x), _reference(obs_power, centric, x), x[3]
    )
    assert all(e < b for e, b in zip(errors, BOUNDS)), (errors, BOUNDS)


@pytest.mark.parametrize("centric", [False, True], ids=["acentric", "centric"])
@pytest.mark.parametrize("name", KERNELS)
def test_ml_i_survives_a_vanishing_model_error(name, centric):
    """``Fc / Sigma = 5e10``, whose fourth power float32 cannot hold. The integrand is
    then a few ulps of ``t`` wide, which sets the bound."""
    x = [torch.tensor([v], dtype=torch.float64) for v in (25.0, 1.0, 5.0, 1e-10)]
    got = _fused(_kernel(name), 2, centric, x)
    assert all(torch.isfinite(t).all() for t in got)
    want = _reference(2, centric, x)[0]
    torch.testing.assert_close(got[0], want, rtol=0, atol=0.02)


@pytest.mark.parametrize("bad", range(4), ids=["obs", "sigma", "Fc", "Sigma"])
@pytest.mark.parametrize("obs_power,centric", LIKELIHOODS)
@pytest.mark.parametrize("name", KERNELS)
def test_a_nan_input_gives_nan_for_that_reflection_only(name, obs_power, centric, bad):
    """The loss is then non-finite and ``validate_loss`` rejects the step; a kernel that
    raised, or returned a number, would take that decision away from it."""
    row = _kernel(name)
    x = _regime("typical", obs_power)
    clean = _fused(row, obs_power, centric, x)
    x[bad][7] = math.nan
    dirty = _fused(row, obs_power, centric, x)
    others = torch.arange(N) != 7
    for c, d in zip(clean, dirty):
        assert torch.isnan(d[7])
        torch.testing.assert_close(d[others], c[others], rtol=0, atol=0)


@pytest.mark.parametrize("name", KERNELS)
def test_strided_and_empty_inputs(name):
    """A view is read by its elements, not by its storage; no reflections is no error."""
    row = _kernel(name)
    x = _regime("typical", 2)
    dense = _fused(row, 2, False, x)
    # float32 on the device first, so that the stride survives to the kernel.
    wide = [
        torch.stack([t, -t], dim=1).to(torch.float32).to(row.device)[:, 0] for t in x
    ]
    assert not wide[0].is_contiguous()
    kernel = row.resolve(False)
    strided = _evaluate(lambda *a: kernel(*a, 2, False, F.N_QUAD, F.N_SIGMA), *wide)
    for d, s in zip(dense, strided):
        torch.testing.assert_close(d, s, rtol=0, atol=0)

    for t in _fused(row, 2, False, [v[:0] for v in x]):
        assert t.numel() == 0


# ---------------------------------------------------------------------------
# dispatch
# ---------------------------------------------------------------------------


@pytest.fixture
def recorded(monkeypatch):
    """Names of the rows that run, in order, without running an accelerated one."""
    ran = []

    def run(table, backend, aniso, *args):
        ran.append(backend.name)
        return table.base.resolve(aniso)(*args)

    monkeypatch.setattr(_marginal, "run_or_degrade", run)
    return ran


def _typical_f32(obs_power, device="cpu"):
    return [t.to(torch.float32).to(device) for t in _regime("typical", obs_power)]


@pytest.mark.parametrize("name", KERNELS)
def test_the_targets_reach_the_kernel_of_their_device(name, recorded):
    """The four public functions run the fused row on float32 and, on MPS alone, the
    centric amplitude form too: elsewhere its closed form is exact and cheap."""
    row = _kernel(name)
    amplitude, intensity = (_typical_f32(p, row.device) for p in (1, 2))
    F.acentric_nll(*amplitude)
    K.acentric_intensity_nll(*intensity)
    K.centric_intensity_nll(*intensity)
    assert recorded == [name] * 3
    F.centric_nll(*amplitude)
    assert recorded[3] == (name if name == "mps_metal" else "closed_form")


@pytest.mark.parametrize("name", KERNELS)
def test_a_call_the_kernels_cannot_serve_runs_eager(name, recorded):
    """Observations that want a gradient, inputs that broadcast, and a pinned dispatch.

    The kernels return no gradient for the observation, so without the first rule it
    would come back as zero.
    """
    row = _kernel(name)
    obs, sigma, Fc, Sigma = _typical_f32(2, row.device)
    K.acentric_intensity_nll(obs, sigma.clone().requires_grad_(), Fc, Sigma)
    K.acentric_intensity_nll(obs, sigma, Fc, Sigma[:1])
    with use_portable():
        K.acentric_intensity_nll(obs, sigma, Fc, Sigma)
    assert recorded == ["portable"] * 3


@pytest.mark.parametrize("name", KERNELS)
def test_the_amplitude_nll_stays_even_in_fc(name):
    """The kernels take ``Fc >= 0``; ``acentric_nll`` keeps the evenness of ``I0``, so a
    finite difference across ``Fc = 0`` sees the zero slope there."""
    obs, sigma, Fc, Sigma = _typical_f32(1, _kernel(name).device)
    torch.testing.assert_close(
        F.acentric_nll(obs, sigma, -Fc, Sigma), F.acentric_nll(obs, sigma, Fc, Sigma)
    )


class _ReleaseWithoutTheKernel:
    """An extension module that loads and passes the ABI check but is older."""


def test_an_older_kernels_release_runs_eager_without_a_warning(monkeypatch):
    """``torchref-kernels`` that lacks the entry point is an unavailable backend, not an
    error: same numbers from the eager row, and a reason that names the version."""
    monkeypatch.setattr(native, "native", lambda: _ReleaseWithoutTheKernel())
    monkeypatch.setattr(native, "build_info", lambda: {"version": "0.2.1"})
    x = _typical_f32(2)
    assert "torchref-kernels 0.2.1 has no" in native_xray_ml.why_unavailable()
    assert select(_marginal.MARGINAL_BACKENDS, x).name == "portable"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = K.acentric_intensity_nll(*x)
    with use_portable():
        torch.testing.assert_close(got, K.acentric_intensity_nll(*x), rtol=0, atol=0)


def test_a_missing_kernels_package_runs_eager(monkeypatch):
    monkeypatch.setattr(native, "why_unavailable", lambda: "not installed")
    assert "not installed" in native_xray_ml.why_unavailable()
    assert select(_marginal.MARGINAL_BACKENDS, _typical_f32(2)).name == "portable"


@pytest.mark.mps
def test_a_failing_metal_kernel_degrades_with_a_warning(monkeypatch):
    """The accelerator rows fall back to eager, and say so."""
    from torchref.base.targets.mps import xray_ml

    def boom(*args):
        raise RuntimeError("launch failed")

    x = _typical_f32(2, "mps")
    with use_portable():
        expected = K.acentric_intensity_nll(*x)
    monkeypatch.setattr(xray_ml, "marginal_xray_nll_mps", boom)
    with pytest.warns(TorchRefDegradationWarning, match="mps_metal.*launch failed"):
        got = K.acentric_intensity_nll(*x)
    torch.testing.assert_close(got, expected, rtol=0, atol=0)


@pytest.mark.parametrize("name", KERNELS)
def test_the_compile_switch_does_not_change_the_backend(name, recorded, monkeypatch):
    """``TORCHREF_COMPILE_TARGETS`` is about how the portable row runs, so it leaves a
    device with a fused kernel on that kernel, for both targets alike."""
    row = _kernel(name)
    monkeypatch.setattr(cfg.compile_targets, "_value", True)
    # The recorder runs the base row; keep that from compiling.
    monkeypatch.setattr(F, "_compiled_acentric", lambda key: None)
    F.acentric_nll(*_typical_f32(1, row.device))
    K.acentric_intensity_nll(*_typical_f32(2, row.device))
    assert recorded == [name] * 2


@pytest.mark.parametrize("obs_power,centric", LIKELIHOODS)
@pytest.mark.parametrize("name", KERNELS)
def test_a_second_derivative_raises_and_the_portable_row_gives_it(
    name, obs_power, centric
):
    """The kernels are first-order only. They refuse ``create_graph=True`` rather than
    drop the curvature, and ``use_portable`` is the way to a Hessian on every device."""
    row = _kernel(name)
    if obs_power == 2:
        fn = K.centric_intensity_nll if centric else K.acentric_intensity_nll
    else:
        fn = F.centric_nll if centric else F.acentric_nll
    obs, sigma, Fc, Sigma = _typical_f32(obs_power, row.device)
    Fc = Fc.requires_grad_()

    def curvature():
        (g,) = torch.autograd.grad(
            fn(obs, sigma, Fc, Sigma).sum(), Fc, create_graph=True
        )
        return torch.autograd.grad(g.sum(), Fc)[0]

    if name == "mps_metal" or (obs_power, centric) != (1, True):
        with pytest.raises(RuntimeError, match="second derivative is not implemented"):
            curvature()
    with use_portable():
        assert torch.isfinite(curvature()).all()
