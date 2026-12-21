"""Unit tests for SO(3) helpers, Kabsch superposition, and rigid-motion projection."""

from __future__ import annotations

import math

import pytest
import torch

from torchref.base.alignment import (
    fit_rigid_motion,
    kabsch,
    project_out_rigid_motion,
    rigid_motion_fraction,
    rotation_angle,
    rotation_angle_deg,
    rotation_matrix_euler_xyz,
    so3_exp,
)


def _devices():
    devs = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devs.append(torch.device("mps"))
    return devs


@pytest.mark.unit
@pytest.mark.parametrize("device", _devices())
def test_so3_exp_orthogonality_and_shapes(device):
    """so3_exp returns proper rotations matching single and batched shapes."""
    gen = torch.Generator().manual_seed(0)
    omega = torch.randn(10, 3, generator=gen, dtype=torch.float32).to(device)
    R = so3_exp(omega)
    assert R.shape == (10, 3, 3)
    assert R.device.type == device.type
    assert R.dtype == omega.dtype

    eye = torch.eye(3, device=device, dtype=omega.dtype).expand_as(R)
    assert torch.allclose(R @ R.transpose(-1, -2), eye, atol=1e-5)
    assert torch.allclose(
        torch.linalg.det(R.cpu()), torch.ones(10, dtype=omega.dtype), atol=1e-5
    )

    # Single vector input
    R0 = so3_exp(omega[0])
    assert R0.shape == (3, 3)
    assert torch.allclose(R0, R[0], atol=1e-6)


@pytest.mark.unit
def test_so3_exp_matches_axis_euler_rotations():
    """Axis-aligned rotation vectors match elementary Euler rotations."""
    angle = 0.73
    for axis, euler in (
        ([angle, 0.0, 0.0], [angle, 0.0, 0.0]),
        ([0.0, angle, 0.0], [0.0, angle, 0.0]),
        ([0.0, 0.0, angle], [0.0, 0.0, angle]),
    ):
        R_exp = so3_exp(torch.tensor(axis, dtype=torch.float64))
        R_eul = rotation_matrix_euler_xyz(torch.tensor(euler, dtype=torch.float64))
        assert torch.allclose(R_exp, R_eul, atol=1e-12)


@pytest.mark.unit
def test_so3_exp_smooth_gradient_at_zero():
    """so3_exp is differentiable at omega = 0 and matches finite differences."""
    omega_zero = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(so3_exp, (omega_zero,), eps=1e-6, atol=1e-6)

    omega_small = torch.tensor([1e-5, -2e-5, 3e-5], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(so3_exp, (omega_small,), eps=1e-6, atol=1e-6)

    omega_large = torch.tensor([0.4, -0.8, 0.3], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(so3_exp, (omega_large,), eps=1e-6, atol=1e-6)

    # Also finite in float32 at exact zero
    omega_f32 = torch.zeros(3, dtype=torch.float32, requires_grad=True)
    R = so3_exp(omega_f32)
    (R * torch.arange(9, dtype=torch.float32).reshape(3, 3)).sum().backward()
    assert torch.isfinite(omega_f32.grad).all()


@pytest.mark.unit
def test_rotation_angle_accuracy_across_range():
    """rotation_angle recovers angles accurately from 1e-4 deg up to 180 deg in float32."""
    angles_deg = torch.tensor([0.0, 1e-4, 0.01, 1.0, 45.0, 135.0, 180.0], dtype=torch.float32)
    axis = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float32)
    axis = axis / axis.norm()
    omega = torch.deg2rad(angles_deg)[:, None] * axis[None, :]
    R = so3_exp(omega)

    got_deg = rotation_angle_deg(R)
    got_rad = rotation_angle(R)
    assert torch.allclose(got_rad, torch.deg2rad(angles_deg), atol=1e-5)
    assert torch.allclose(got_deg, angles_deg, atol=1e-3)


@pytest.mark.unit
@pytest.mark.parametrize("device", _devices())
def test_kabsch_exact_recovery_and_proper_determinant(device):
    """kabsch recovers exact rigid transforms (uniform & weighted) with det = +1."""
    gen = torch.Generator().manual_seed(7)
    mobile = torch.randn(40, 3, generator=gen, dtype=torch.float32).to(device)
    R_true = so3_exp(torch.tensor([0.5, -0.9, 0.4], dtype=torch.float32, device=device))
    t_true = torch.tensor([3.2, -1.7, 5.4], dtype=torch.float32, device=device)
    target = mobile @ R_true.T + t_true

    R_hat, t_hat = kabsch(mobile, target)
    assert R_hat.device.type == device.type
    assert R_hat.dtype == mobile.dtype
    assert torch.allclose(R_hat, R_true, atol=1e-5)
    assert torch.allclose(t_hat, t_true, atol=1e-4)

    # Weighted recovery
    weights = torch.linspace(0.5, 2.0, 40, dtype=torch.float32, device=device)
    R_w, t_w = kabsch(mobile, target, weights=weights)
    assert torch.allclose(R_w, R_true, atol=1e-5)
    assert torch.allclose(t_w, t_true, atol=1e-4)

    # Reflected target still yields proper rotation det = +1
    reflected = target * torch.tensor([1.0, 1.0, -1.0], device=device)
    R_ref, _ = kabsch(mobile, reflected)
    assert math.isclose(float(torch.linalg.det(R_ref.cpu())), 1.0, abs_tol=1e-5)


@pytest.mark.unit
def test_kabsch_differentiable():
    """Gradients flow cleanly through kabsch in float64."""
    gen = torch.Generator().manual_seed(11)
    mobile = torch.randn(12, 3, generator=gen, dtype=torch.float64, requires_grad=True)
    R_true = so3_exp(torch.tensor([0.3, 0.4, -0.2], dtype=torch.float64))
    target = (mobile.detach() @ R_true.T + torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64))
    target = target + 0.05 * torch.randn(12, 3, generator=gen, dtype=torch.float64)

    def aligned_sum(m):
        R, t = kabsch(m, target)
        return (m @ R.T + t).pow(2).sum()

    assert torch.autograd.gradcheck(aligned_sum, (mobile,), eps=1e-6, atol=1e-5)


@pytest.mark.unit
@pytest.mark.parametrize("device", _devices())
def test_rigid_motion_fit_and_projection(device):
    """fit_rigid_motion isolates v + w x (x - c); project_out_rigid_motion strips it in backward."""
    gen = torch.Generator().manual_seed(42)
    coords = torch.randn(4, 25, 3, generator=gen, dtype=torch.float32).to(device)
    centre = coords.reshape(-1, 3).mean(dim=0)
    r = coords - centre

    v = torch.tensor([1.5, -0.7, 0.3], dtype=torch.float32, device=device)
    w = torch.tensor([0.2, -0.4, 0.6], dtype=torch.float32, device=device)
    pure_rigid = v + torch.linalg.cross(w.expand_as(r), r, dim=-1)

    fitted = fit_rigid_motion(pure_rigid, coords)
    assert torch.allclose(fitted, pure_rigid, atol=1e-5)
    assert math.isclose(rigid_motion_fraction(pure_rigid, coords), 1.0, abs_tol=1e-5)

    # Pure radial expansion has zero net force and zero net torque
    radial = r.clone()
    assert rigid_motion_fraction(radial, coords) < 1e-5

    # Autograd projection strips net force and torque from a combined gradient
    x = coords.clone().requires_grad_(True)
    y = project_out_rigid_motion(x)
    assert torch.equal(y.detach(), x.detach())
    combined = pure_rigid + 0.5 * radial
    (y * combined).sum().backward()

    grad = x.grad
    assert grad.shape == coords.shape
    assert rigid_motion_fraction(grad, coords) < 1e-5
    # Net force == 0, net torque == 0
    assert torch.allclose(grad.reshape(-1, 3).sum(dim=0), torch.zeros(3, device=device), atol=1e-4)
    net_torque = torch.linalg.cross(r.reshape(-1, 3), grad.reshape(-1, 3), dim=-1).sum(dim=0)
    assert torch.allclose(net_torque, torch.zeros(3, device=device), atol=1e-3)


@pytest.mark.unit
def test_so3_exp_float32_gradient_matches_float64_at_small_angles():
    """No loss of precision between the Taylor branch and angles near one radian."""
    axis = torch.tensor([0.36, -0.48, 0.8], dtype=torch.float64)
    weight = torch.arange(9.0, dtype=torch.float64).reshape(3, 3) / 9.0

    def gradient(theta, dtype):
        omega = (axis * theta).to(dtype).requires_grad_(True)
        (so3_exp(omega) * weight.to(dtype)).sum().backward()
        return omega.grad.double()

    for theta in (0.0, 5e-5, 1.1e-4, 3e-4, 1e-3, 1e-2, 0.1, 1.0):
        error = gradient(theta, torch.float32) - gradient(theta, torch.float64)
        assert error.abs().max() < 2e-6, theta


@pytest.mark.unit
def test_rotation_angle_gradient_is_finite_at_zero_and_pi():
    """The cusps at 0 and pi do not poison a batch with NaN gradients."""
    half_turn = torch.diag(torch.tensor([1.0, -1.0, -1.0]))
    generic = so3_exp(torch.tensor([0.3, -0.2, 0.5]))
    batch = torch.stack([torch.eye(3), half_turn, generic]).requires_grad_(True)
    rotation_angle(batch).sum().backward()
    assert torch.isfinite(batch.grad).all()
    assert batch.grad[2].abs().max() > 0


@pytest.mark.unit
@pytest.mark.parametrize("weighted", [False, True])
def test_kabsch_gradient_for_symmetric_points(weighted):
    """A symmetric point set has equal singular values but a unique, smooth rotation."""
    octahedron = torch.cat([torch.eye(3), -torch.eye(3)]).to(torch.float64) * 1.6
    weights = torch.full((6,), 2.0, dtype=torch.float64) if weighted else None
    rotation = so3_exp(torch.tensor([0.3, 0.4, -0.2], dtype=torch.float64))
    for target in (octahedron, octahedron @ rotation.T + 1.0):
        mobile = octahedron.clone().requires_grad_(True)
        assert torch.autograd.gradcheck(
            lambda m: kabsch(m, target, weights), (mobile,), eps=1e-6, atol=1e-6
        )


@pytest.mark.unit
@pytest.mark.parametrize("mirror", [False, True])
def test_kabsch_gradient_for_generic_points(mirror):
    """The rotation's gradient is exact, also where the reflection guard is active."""
    gen = torch.Generator().manual_seed(2)
    mobile = torch.randn(9, 3, generator=gen, dtype=torch.float64, requires_grad=True)
    target = mobile.detach() + 0.1 * torch.randn(
        9, 3, generator=gen, dtype=torch.float64
    )
    if mirror:
        target = target * torch.tensor([1.0, 1.0, -1.0], dtype=torch.float64)
    target.requires_grad_(True)
    assert torch.autograd.gradcheck(kabsch, (mobile, target), eps=1e-6, atol=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize("n", [1, 2, 5])
def test_kabsch_gradient_is_finite_where_the_rotation_is_undetermined(n):
    """Collinear sets and a single point give a finite float32 gradient."""
    direction = torch.tensor([0.3, 0.5, 0.8])
    points = 40.0 + torch.arange(float(n))[:, None] * direction
    mobile = points.clone().requires_grad_(True)
    rotation, translation = kabsch(mobile, points)
    (rotation.sum() + translation.sum()).backward()
    assert torch.isfinite(mobile.grad).all()
    assert mobile.grad.abs().max() < 1e3


@pytest.mark.unit
def test_atom_reductions_go_through_the_chunked_product(monkeypatch):
    """Sums over atoms use ``utils.matmul``, which is what keeps them right on M1/M2."""
    from torchref.base.alignment import rotation as module

    lengths = []

    def recording(a, b):
        lengths.append(a.shape[-1])
        return a @ b

    monkeypatch.setattr(module, "matmul", recording)
    points = torch.randn(50, 3, generator=torch.Generator().manual_seed(1))
    kabsch(points, points)
    kabsch(points, points, torch.ones(50))
    fit_rigid_motion(points, points)
    assert lengths == [50, 50, 50]


@pytest.mark.unit
@pytest.mark.parametrize("device", _devices())
def test_large_atom_counts_match_float64(device):
    """Above 32767 atoms kabsch and fit_rigid_motion agree with a float64 reference."""
    gen = torch.Generator().manual_seed(9)
    mobile = torch.randn(40_000, 3, generator=gen, dtype=torch.float32) * 30.0
    rotation = so3_exp(torch.tensor([0.5, -0.9, 0.4]))
    target = mobile @ rotation.T + torch.randn(40_000, 3, generator=gen)
    found, _ = kabsch(mobile.to(device), target.to(device))
    expected, _ = kabsch(mobile.double(), target.double())
    assert torch.allclose(found.cpu().double(), expected, rtol=0.0, atol=2e-6)

    fitted = fit_rigid_motion(target.to(device), mobile.to(device))
    reference = fit_rigid_motion(target.double(), mobile.double())
    assert torch.allclose(fitted.cpu().double(), reference, rtol=0.0, atol=1e-3)


@pytest.mark.unit
def test_fit_rigid_motion_on_collinear_atoms():
    """The free rotation about a collinear set does not leak into the fit."""
    along = torch.arange(6.0)[:, None] * torch.tensor([0.3, 0.5, 0.8]) + 40.0
    spin = torch.tensor([0.2, -0.4, 0.1])
    centred = along - along.mean(dim=0)
    field = torch.linalg.cross(spin.expand_as(centred), centred, dim=-1)
    fitted = fit_rigid_motion(field, along)
    assert torch.allclose(fitted, field, atol=1e-5)
