"""Rotation parametrizations, SO(3) helpers, Kabsch superposition and rigid projection."""

from __future__ import annotations

from typing import Optional

import torch

from torchref.utils.matmul import matmul

#: Squared rotation-angle threshold below which :func:`so3_exp` uses its Taylor series.
_SMALL_ANGLE_SQ = 1e-8


def rotation_matrix_euler_zyz(
    angles: torch.Tensor,
) -> torch.Tensor:
    """
    Create rotation matrix from ZYZ Euler angles (differentiable PyTorch version).

    R = Rz(alpha) @ Ry(beta) @ Rz(gamma)

    Parameters
    ----------
    angles : torch.Tensor
        Tensor of three rotation angles (alpha, beta, gamma) in radians.
        Or shape (B, 3) for batched input. The function will return (B, 3, 3) in that case.

    Returns
    -------
    torch.Tensor
        Rotation matrix of shape (3, 3), or (B, 3, 3) for batched input.
    """

    batched = True

    if angles.dim() == 1:
        angles = angles.unsqueeze(0)
        batched = False

    ca, sa = torch.cos(angles[:, 0]), torch.sin(angles[:, 0])
    cb, sb = torch.cos(angles[:, 1]), torch.sin(angles[:, 1])
    cg, sg = torch.cos(angles[:, 2]), torch.sin(angles[:, 2])

    # Build rotation matrix element by element
    R = torch.stack(
        [
            torch.stack(
                [ca * cb * cg - sa * sg, -ca * cb * sg - sa * cg, ca * sb], dim=1
            ),
            torch.stack(
                [sa * cb * cg + ca * sg, -sa * cb * sg + ca * cg, sa * sb], dim=1
            ),
            torch.stack([-sb * cg, sb * sg, cb], dim=1),
        ],
        dim=1,
    )

    return R if batched else R.squeeze(0)


def rotation_matrix_euler_xyz(
    angles: torch.Tensor,
) -> torch.Tensor:
    """
    Create rotation matrix from XYZ Euler angles (differentiable PyTorch version).

    R = Rz(gamma) @ Ry(beta) @ Rx(alpha). Distinct world axes, so unlike ZYZ
    there is no gimbal-lock singularity at beta=0.

    Parameters
    ----------
    angles : torch.Tensor
        Tensor of three rotation angles (alpha, beta, gamma) in radians,
        applied as Rx(alpha), Ry(beta), Rz(gamma) — outer product Rz·Ry·Rx.
        Shape (3,) or (B, 3); returns (3, 3) or (B, 3, 3) respectively.

    Returns
    -------
    torch.Tensor
        3x3 rotation matrix (or batched (B, 3, 3)).
    """
    batched = True
    if angles.dim() == 1:
        angles = angles.unsqueeze(0)
        batched = False

    ca, sa = torch.cos(angles[:, 0]), torch.sin(angles[:, 0])
    cb, sb = torch.cos(angles[:, 1]), torch.sin(angles[:, 1])
    cg, sg = torch.cos(angles[:, 2]), torch.sin(angles[:, 2])

    # R = Rz(g) @ Ry(b) @ Rx(a). Expansion of the product:
    R = torch.stack(
        [
            torch.stack(
                [cg * cb, cg * sb * sa - sg * ca, cg * sb * ca + sg * sa], dim=1
            ),
            torch.stack(
                [sg * cb, sg * sb * sa + cg * ca, sg * sb * ca - cg * sa], dim=1
            ),
            torch.stack([-sb, cb * sa, cb * ca], dim=1),
        ],
        dim=1,
    )

    return R if batched else R.squeeze(0)


def so3_exp(omega: torch.Tensor) -> torch.Tensor:
    """Map rotation vectors in ``so(3)`` to rotation matrices in ``SO(3)``.

    Uses Rodrigues' formula with a Taylor series near zero so both the value and
    its gradient remain finite and accurate at ``omega = 0``.

    Parameters
    ----------
    omega : torch.Tensor
        Rotation vectors (unit axis times angle in radians), shape ``(..., 3)``.

    Returns
    -------
    torch.Tensor
        Proper rotation matrices of shape ``(..., 3, 3)``, same dtype and device
        as ``omega``.
    """
    theta_sq = (omega * omega).sum(dim=-1, keepdim=True).unsqueeze(-1)
    small = theta_sq < _SMALL_ANGLE_SQ
    # torch.where backpropagates through both branches; keep the exact branch
    # strictly positive where unused so sqrt's backward never divides by zero.
    safe_sq = torch.where(small, torch.ones_like(theta_sq), theta_sq)
    safe = torch.sqrt(safe_sq)
    sin_term = torch.where(small, 1.0 - theta_sq / 6.0, torch.sin(safe) / safe)
    # 2 sin^2(theta/2) for 1 - cos(theta), which cancels to nothing in float32 below
    # theta ~ 3e-4 and takes the gradient with it.
    cos_term = torch.where(
        small, 0.5 - theta_sq / 24.0, 2.0 * torch.sin(0.5 * safe) ** 2 / safe_sq
    )
    wx, wy, wz = omega.unbind(dim=-1)
    zero = torch.zeros_like(wx)
    skew = torch.stack(
        [zero, -wz, wy, wz, zero, -wx, -wy, wx, zero], dim=-1
    ).reshape(*omega.shape[:-1], 3, 3)
    eye = torch.eye(3, dtype=omega.dtype, device=omega.device).expand_as(skew)
    return eye + sin_term * skew + cos_term * (skew @ skew)


def rotation_angle(rotation: torch.Tensor) -> torch.Tensor:
    """Geodesic rotation angle in radians of each proper rotation matrix.

    Uses ``atan2(||vee(R - R^T)|| / 2, (tr(R) - 1) / 2)`` rather than ``arccos``
    so small angles stay accurate in float32. The angle has a cusp at 0 and at
    ``pi``; the gradient returned there is finite, with nothing from the sine term.

    Parameters
    ----------
    rotation : torch.Tensor
        Rotation matrices of shape ``(..., 3, 3)``.

    Returns
    -------
    torch.Tensor
        Rotation angles in ``[0, pi]`` radians, shape ``(...,)``.
    """
    cos_theta = (rotation.diagonal(dim1=-2, dim2=-1).sum(dim=-1) - 1.0) * 0.5
    vx = rotation[..., 2, 1] - rotation[..., 1, 2]
    vy = rotation[..., 0, 2] - rotation[..., 2, 0]
    vz = rotation[..., 1, 0] - rotation[..., 0, 1]
    sin_sq = vx * vx + vy * vy + vz * vz
    zero = sin_sq == 0
    # sqrt's backward divides by zero there, and where() propagates both branches.
    root = torch.sqrt(torch.where(zero, torch.ones_like(sin_sq), sin_sq))
    sin_theta = 0.5 * torch.where(zero, torch.zeros_like(root), root)
    return torch.atan2(sin_theta, cos_theta)


def rotation_angle_deg(rotation: torch.Tensor) -> torch.Tensor:
    """Geodesic rotation angle in degrees of each proper rotation matrix.

    Parameters
    ----------
    rotation : torch.Tensor
        Rotation matrices of shape ``(..., 3, 3)``.

    Returns
    -------
    torch.Tensor
        Rotation angles in ``[0, 180]`` degrees, shape ``(...,)``.
    """
    return torch.rad2deg(rotation_angle(rotation))


def kabsch(
    mobile: torch.Tensor,
    target: torch.Tensor,
    weights: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Least-squares proper rigid transform ``R @ mobile_i + t ~= target_i``.

    Minimises ``sum_i w_i ||R @ mobile_i + t - target_i||^2`` over proper
    rotations ``R in SO(3)`` (``det(R) = +1``) and translations ``t``.

    Parameters
    ----------
    mobile : torch.Tensor
        Mobile point set of shape ``(N, 3)`` in Å.
    target : torch.Tensor
        Target point set of shape ``(N, 3)`` in Å.
    weights : torch.Tensor, optional
        Non-negative per-point weights of shape ``(N,)``. Uniform if ``None``.

    Returns
    -------
    rotation : torch.Tensor
        Proper rotation matrix of shape ``(3, 3)``, same dtype and device as
        ``mobile``.
    translation : torch.Tensor
        Translation vector of shape ``(3,)`` in Å, same dtype and device as
        ``mobile``.

    Raises
    ------
    ValueError
        If point sets do not have matching ``(N, 3)`` shapes or weights have
        non-positive total mass.

    Notes
    -----
    Differentiable once, not twice. Where the points leave the rotation undetermined
    (collinear sets, a single point) the gradient omits the free directions.
    """
    if mobile.ndim != 2 or mobile.shape[-1] != 3 or target.shape != mobile.shape:
        raise ValueError(
            f"mobile and target must have matching shape (N, 3), got "
            f"{tuple(mobile.shape)} and {tuple(target.shape)}"
        )
    out_dtype = mobile.dtype
    out_device = mobile.device

    if weights is None:
        mobile_c = mobile.mean(dim=0)
        target_c = target.mean(dim=0)
        dm = mobile - mobile_c
        dt = target - target_c
        cov = matmul(dt.T, dm)
    else:
        w = weights.to(device=out_device, dtype=out_dtype).reshape(-1)
        if w.shape[0] != mobile.shape[0]:
            raise ValueError(
                f"weights length {w.shape[0]} does not match N={mobile.shape[0]}"
            )
        w_sum = w.sum()
        if float(w_sum.detach().item()) <= 0.0:
            raise ValueError("weights must have positive sum")
        w_norm = w / w_sum
        mobile_c = (w_norm.unsqueeze(1) * mobile).sum(dim=0)
        target_c = (w_norm.unsqueeze(1) * target).sum(dim=0)
        dm = mobile - mobile_c
        dt = target - target_c
        cov = matmul((dt * w_norm.unsqueeze(1)).T, dm)

    # 3x3 SVD on CPU in float64: MPS lacks native SVD and float64, so move to
    # CPU before upcasting and downcast before moving back (autograd stays intact).
    cov64 = cov.cpu().to(dtype=torch.float64)  # dtype-ok: 3x3 SVD in f64 on CPU for conditioning and MPS
    with torch.no_grad():
        u, _, vh = torch.linalg.svd(cov64)
        flip = torch.ones(3, dtype=cov64.dtype)
        flip[2] = torch.linalg.det(u @ vh).sign()
        best = (u * flip) @ vh
        sym = best.T @ cov64
        sym = 0.5 * (sym + sym.T)
        stiffness = sym.trace() * torch.eye(3, dtype=cov64.dtype) - sym
        compliance = torch.linalg.pinv(
            stiffness, rtol=10 * torch.finfo(out_dtype).eps, hermitian=True
        )
    # The optimum's own first-order condition carries the gradient: best^T cov is
    # symmetric there, and a change in cov turns the rotation by compliance @ torque.
    # Backpropagating through the SVD instead gives NaN for equal singular values,
    # which any symmetric point set has although its best rotation is unique.
    skew = best.T @ cov64
    torque = torch.stack(
        [skew[2, 1] - skew[1, 2], skew[0, 2] - skew[2, 0], skew[1, 0] - skew[0, 1]]
    )
    rotation = best @ so3_exp(compliance @ torque)
    rotation = rotation.to(dtype=out_dtype).to(device=out_device)
    translation = target_c - rotation @ mobile_c
    return rotation, translation


def fit_rigid_motion(
    field: torch.Tensor,
    coordinates: torch.Tensor,
) -> torch.Tensor:
    """Least-squares fit of an infinitesimal rigid motion ``v + w x (x - c)``.

    Centring ``coordinates`` on ``c = mean(coordinates)`` decouples the
    translation ``v = mean(field)`` from the angular velocity ``w``, which solves
    the 3x3 inertia system ``I w = sum_i r_i x f_i``.

    Parameters
    ----------
    field : torch.Tensor
        Per-atom vector field of shape ``(..., 3)`` (e.g. a coordinate gradient).
        Leading axes are treated as one joint rigid body.
    coordinates : torch.Tensor
        Atomic coordinates in Å, same shape as ``field``.

    Returns
    -------
    torch.Tensor
        Fitted rigid-body component, same shape, dtype and device as ``field``.
    """
    if field.shape != coordinates.shape or field.shape[-1] != 3:
        raise ValueError(
            f"field and coordinates must have matching shape (..., 3), got "
            f"{tuple(field.shape)} and {tuple(coordinates.shape)}"
        )
    orig_shape = field.shape
    out_dtype = field.dtype
    out_device = field.device

    f = field.reshape(-1, 3)
    x = coordinates.reshape(-1, 3).to(device=out_device, dtype=out_dtype)
    r = x - x.mean(dim=0, keepdim=True)
    v = f.mean(dim=0, keepdim=True)
    f_centred = f - v

    inertia = (r * r).sum() * torch.eye(3, dtype=out_dtype, device=out_device)
    inertia = (inertia - matmul(r.T, r)).detach()
    torque = torch.linalg.cross(r, f_centred, dim=-1).sum(dim=0).detach()

    # The 3x3 solve runs on CPU in float64: MPS has no pinv. The cutoff drops the
    # free rotation about a collinear set, whose inertia is rounding noise.
    pinv = torch.linalg.pinv(
        inertia.cpu().to(dtype=torch.float64),  # dtype-ok: 3x3 inertia solve on CPU
        rtol=10 * torch.finfo(out_dtype).eps,
        hermitian=True,
    )
    omega = pinv @ torque.cpu().to(dtype=torch.float64)  # dtype-ok: 3x3 inertia solve on CPU
    w = omega.to(dtype=out_dtype).to(device=out_device)

    rigid = v + torch.linalg.cross(w.unsqueeze(0).expand_as(r), r, dim=-1)
    return rigid.reshape(orig_shape)


def rigid_motion_fraction(
    field: torch.Tensor,
    coordinates: torch.Tensor,
) -> float:
    """Fraction of a per-atom vector field's norm explained by a rigid motion.

    Parameters
    ----------
    field : torch.Tensor
        Per-atom vector field of shape ``(..., 3)``.
    coordinates : torch.Tensor
        Atomic coordinates in Å, same shape as ``field``.

    Returns
    -------
    float
        Ratio ``||rigid|| / ||field||`` in ``[0, 1]`` (``0.0`` when ``field`` is
        identically zero).
    """
    with torch.no_grad():
        total_norm = float(field.norm().item())
        if total_norm == 0.0:
            return 0.0
        fitted = fit_rigid_motion(field, coordinates)
        return float(min(1.0, fitted.norm().item() / total_norm))


class _ProjectOutRigidMotion(torch.autograd.Function):
    """Identity in forward; removes the common rigid-body component in backward."""

    @staticmethod
    def forward(ctx, coordinates: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(coordinates.detach())
        return coordinates.view_as(coordinates)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        (coordinates,) = ctx.saved_tensors
        rigid = fit_rigid_motion(grad_output, coordinates)
        return grad_output - rigid


def project_out_rigid_motion(coordinates: torch.Tensor) -> torch.Tensor:
    """Identity on ``coordinates`` whose backward strips common rigid-body motion.

    Useful when a loss is evaluated at a pose fitted to a different objective:
    projecting out the net force and torque keeps coordinate updates purely
    internal.

    Parameters
    ----------
    coordinates : torch.Tensor
        Atomic coordinates in Å, shape ``(..., 3)``. All leading dimensions are
        treated as one joint body.

    Returns
    -------
    torch.Tensor
        Same values and shape as ``coordinates``, with rigid-body gradient
        projection attached in backward.
    """
    return _ProjectOutRigidMotion.apply(coordinates)
