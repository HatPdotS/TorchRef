"""Unit tests for centring vectors, allowed origin shifts, polar axes, and pose equivalence."""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import gemmi
import numpy as np
import pytest
import torch

from torchref.base.alignment import so3_exp
from torchref.config import get_float_dtype
from torchref.symmetry import (
    Cell,
    OriginShifts,
    SpaceGroup,
    equivalent_poses,
    pose_distance,
    poses_equivalent,
)

_FILES = Path(__file__).resolve().parents[2] / "files"


def _devices():
    devs = [torch.device("cpu")]
    if torch.backends.mps.is_available() and get_float_dtype() != torch.float64:
        devs.append(torch.device("mps"))
    return devs


@pytest.mark.unit
@pytest.mark.parametrize(
    "name, expected_n",
    [
        ("P 1", 1),
        ("P 21 21 21", 1),
        ("C 2", 2),
        ("I 2 2 2", 2),
        ("R 3:H", 3),
        ("R 3:R", 1),
        ("F 2 2 2", 4),
    ],
)
def test_centring_vectors_counts(name, expected_n):
    """centring_vectors returns the lattice-centring order for primitive and centred groups."""
    sg = SpaceGroup(name)
    cen = sg.centring_vectors()
    assert cen.shape == (expected_n, 3)
    # Zero translation is always present
    assert torch.any(cen.abs().sum(dim=-1) < 1e-6)


@pytest.mark.unit
@pytest.mark.parametrize(
    "name, n_disc, n_cont",
    [
        ("P 1", 1, 3),
        ("P 1 m 1", 2, 2),
        ("C m", 1, 2),
        ("P 21", 4, 1),
        ("P 21 21 21", 8, 0),
        ("C 2", 2, 1),
        ("C 2 2 21", 4, 0),
        ("P 31", 3, 1),
        ("R 3:H", 1, 1),
        ("R 3:R", 1, 1),
        ("P 41", 2, 1),
        ("P 41 21 2", 4, 0),
        ("I 41 2 2", 2, 0),
        ("P 61", 1, 1),
        ("I 2 2 2", 4, 0),
        ("F 2 2 2", 4, 0),
        ("P 41 3 2", 2, 0),
        ("F 41 3 2", 2, 0),
        ("I 21 3", 1, 0),
        ("F d -3 m:1", 2, 0),
    ],
)
def test_allowed_origin_shifts_known_groups(name, n_disc, n_cont):
    """allowed_origin_shifts matches International Tables counts across crystal systems."""
    sg = SpaceGroup(name)
    shifts = sg.allowed_origin_shifts()
    assert isinstance(shifts, OriginShifts)
    assert shifts.discrete.shape == (n_disc, 3)
    assert shifts.continuous.shape == (n_cont, 3)
    assert torch.allclose(
        shifts.discrete[0],
        torch.zeros(3, dtype=shifts.discrete.dtype, device=shifts.discrete.device),
    )
    assert torch.equal(sg.polar_axes(), shifts.continuous)


@pytest.mark.unit
def test_allowed_origin_shifts_invariants_all_230_spacegroups():
    """Every shift for all 230 space groups satisfies the Euclidean normalizer equation."""
    eye = torch.eye(3, dtype=torch.float64)
    for num in range(1, 231):
        sg = SpaceGroup(num, dtype=torch.float64, device=torch.device("cpu"))
        shifts = sg.allowed_origin_shifts()
        cen = sg.centring_vectors()
        R = sg.matrices

        # Every discrete shift maps (I - R) t into Z^3 + centring
        for t in shifts.discrete:
            imgs = torch.einsum("sij,j->si", eye - R, t)
            diff = imgs[:, None, :] - cen[None, :, :]
            res = (diff - torch.round(diff)).abs().amax(dim=-1)
            assert (res < 1e-5).any(dim=-1).all(), f"SG {num} ({sg.hm}) discrete shift failed"

        # Every continuous polar axis satisfies (I - R) v == 0
        for v in shifts.continuous:
            imgs = torch.einsum("sij,j->si", eye - R, v)
            assert imgs.abs().max() < 1e-5, f"SG {num} ({sg.hm}) polar axis failed"


@pytest.mark.unit
def test_rhombohedral_non_axial_polar_axis():
    """R 3:R has the non-axial polar axis along [1, 1, 1] / sqrt(3)."""
    sg = SpaceGroup("R 3:R")
    polar = sg.polar_axes()
    expected = torch.full(
        (1, 3), 1.0 / (3.0**0.5), dtype=polar.dtype, device=polar.device
    )
    assert torch.allclose(polar.abs(), expected, atol=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize("device", _devices())
def test_origin_shifts_device_and_cache_invalidation(device):
    """Derived symmetry tensors follow device moves and clear cached values on .to()."""
    sg = SpaceGroup("P 21", device=device)
    shifts = sg.allowed_origin_shifts()
    assert shifts.discrete.device.type == device.type
    assert shifts.continuous.device.type == device.type
    assert sg.centring_vectors().device.type == device.type

    sg_cpu = sg.to("cpu")
    assert sg_cpu.allowed_origin_shifts().discrete.device.type == "cpu"


@pytest.mark.unit
def test_cartesian_rotations_and_mismatch_error():
    """cartesian_rotations returns orthogonal matrices and rejects incompatible cells."""
    cell = Cell([40.0, 50.0, 60.0, 90.0, 90.0, 90.0])
    sg = SpaceGroup("C 2 2 21")
    R_uniq = sg.cartesian_rotations(cell, unique=True)
    R_all = sg.cartesian_rotations(cell, unique=False)
    assert R_uniq.shape == (4, 3, 3)
    assert R_all.shape == (8, 3, 3)
    eye = torch.eye(3, dtype=R_uniq.dtype, device=R_uniq.device).expand_as(R_uniq)
    assert torch.allclose(R_uniq @ R_uniq.transpose(-1, -2), eye, atol=1e-6)

    # Incompatible monoclinic cell for cubic space group must raise
    bad_cell = Cell([40.0, 50.0, 60.0, 90.0, 105.0, 90.0])
    with pytest.raises(ValueError, match="not orthogonal"):
        SpaceGroup("P 41 3 2").cartesian_rotations(bad_cell)


@pytest.mark.unit
@pytest.mark.parametrize(
    "sg_name, cell_params",
    [
        ("P 21 21 21", [40.0, 50.0, 60.0, 90.0, 90.0, 90.0]),
        ("P 21", [42.0, 55.0, 48.0, 90.0, 104.0, 90.0]),
        ("C 2", [65.0, 40.0, 52.0, 90.0, 112.0, 90.0]),
        ("P 31", [50.0, 50.0, 70.0, 90.0, 90.0, 120.0]),
        ("R 3:R", [50.0, 50.0, 50.0, 75.0, 75.0, 75.0]),
        ("P 1", [35.0, 40.0, 45.0, 82.0, 77.0, 96.0]),
        ("P -1", [35.0, 40.0, 45.0, 82.0, 77.0, 96.0]),
    ],
)
def test_pose_distance_zero_under_symmetry_centring_origin_and_polar(sg_name, cell_params):
    """Equivalent placements under any op, centring, discrete or polar shift have distance (0, 0)."""
    cell = Cell(cell_params, dtype=torch.float64, device=torch.device("cpu"))
    sg = SpaceGroup(sg_name, dtype=torch.float64, device=torch.device("cpu"))
    B = cell.fractional_matrix
    B_inv = cell.inv_fractional_matrix

    R1 = so3_exp(torch.tensor([0.6, -0.4, 0.9], dtype=torch.float64))
    p1 = torch.tensor([11.3, 17.8, 22.1], dtype=torch.float64)

    R_cart = sg.cartesian_rotations(cell, unique=False, proper_only=False)
    shifts = sg.allowed_origin_shifts()

    # Pick last proper op (exercising centring when present) + last discrete origin shift
    # + integer lattice shift + arbitrary continuous polar shift
    proper_ops = [i for i in range(sg.n_ops) if float(torch.linalg.det(R_cart[i])) > 0]
    op_idx = proper_ops[-1]
    disc_shift = shifts.discrete[-1]
    lattice = torch.tensor([2.0, -1.0, 3.0], dtype=torch.float64)
    polar_shift = torch.zeros(3, dtype=torch.float64)
    if len(shifts.continuous) > 0:
        polar_shift = (
            torch.linspace(0.37, 0.83, len(shifts.continuous), dtype=torch.float64)
            @ shifts.continuous
        )

    R2 = R_cart[op_idx] @ R1
    p2_frac = sg.matrices[op_idx] @ (B_inv @ p1) + sg.translations[op_idx] + disc_shift + lattice + polar_shift
    p2 = B @ p2_frac

    angle, dist = pose_distance(R1, p1, R2, p2, cell, sg)
    assert angle < 1e-4, f"{sg_name}: residual angle {angle}"
    assert dist < 1e-4, f"{sg_name}: residual shift {dist}"
    assert poses_equivalent(R1, p1, R2, p2, cell, sg)


@pytest.mark.unit
def test_pose_distance_measures_controlled_perturbation():
    """Controlled rotation and translation perturbations are recovered by pose_distance."""
    cell = Cell([50.0, 60.0, 70.0, 90.0, 90.0, 90.0])
    sg = SpaceGroup("P 21 21 21")
    R1 = so3_exp(torch.tensor([0.3, -0.5, 0.2]))
    p1 = torch.tensor([10.0, 12.0, 14.0])

    # Small perturbation: 5 deg rotation and 2.5 A translation
    delta_R = so3_exp(torch.tensor([torch.deg2rad(torch.tensor(5.0)).item(), 0.0, 0.0]))
    R2 = delta_R @ R1
    p2 = p1 + torch.tensor([2.5, 0.0, 0.0])

    angle, dist = pose_distance(R1, p1, R2, p2, cell, sg)
    assert abs(angle - 5.0) < 1e-2
    assert abs(dist - 2.5) < 1e-2
    assert not poses_equivalent(R1, p1, R2, p2, cell, sg, max_angle_deg=3.0, max_shift=1.5)
    assert poses_equivalent(R1, p1, R2, p2, cell, sg, max_angle_deg=6.0, max_shift=3.0)


@pytest.mark.unit
def test_equivalent_poses_preserve_structure_factor_amplitudes_1daw():
    """Every equivalent pose of deposited 1DAW reproduces identical |F_calc(h)|."""
    from torchref.io import ReflectionData
    from torchref.model import ModelFT

    data = ReflectionData().load_mtz(str(_FILES / "mtz" / "1DAW.mtz"))
    model = ModelFT(max_res=data.d_min).load_pdb(str(_FILES / "pdb" / "1DAW.pdb"))
    xyz0 = model.xyz().detach().clone()
    hkl = data.hkl[:200]
    with torch.no_grad():
        amp0 = model(hkl).abs()

    poses = equivalent_poses(xyz0, model.cell, model.spacegroup)
    shifts = model.spacegroup.allowed_origin_shifts()
    assert len(poses) == model.spacegroup.n_ops * len(shifts.discrete)

    # Check a representative slice spanning different operations and origin shifts
    sample_indices = sorted({0, 1, len(poses) // 2, len(poses) - 1})
    for idx in sample_indices:
        p = poses[idx]
        xyz_equiv = xyz0 @ p.rotation.T + p.translation
        # Equivalent pose brings COM inside half a unit cell of the origin
        assert p.com_distance == pytest.approx(float(xyz_equiv.mean(dim=0).norm()), rel=1e-4, abs=1e-3)
        # Recompute SFs at the equivalent pose (note: 1DAW has isotropic ADPs; test amplitudes)
        model_copy = model.copy()
        with torch.no_grad():
            model_copy.xyz.refinable_params.copy_(xyz_equiv)
            model_copy.reset_cache()
            amp_equiv = model_copy(hkl).abs()
        rel_err = (amp_equiv - amp0).abs().mean() / amp0.mean()
        assert float(rel_err) < 5e-3, f"pose {idx} changed |F_calc| by {float(rel_err):.4e}"


# Cells whose shortest lattice vectors are far from the given axes, with one group per
# way the lattice enters the search: plain, polar, centred, both, and a polar axis off
# the cell axes.
_OBLIQUE = [
    ("P -1", (10.0, 200.0, 50.0, 90.0, 90.0, 60.0)),
    ("P 1 2 1", (10.0, 50.0, 200.0, 90.0, 125.0, 90.0)),
    ("C 1 2 1", (10.0, 50.0, 200.0, 90.0, 125.0, 90.0)),
    ("P 1 m 1", (10.0, 50.0, 200.0, 90.0, 125.0, 90.0)),
    ("R 3:R", (60.0, 60.0, 60.0, 25.0, 25.0, 25.0)),
]
_BOX = np.array(list(itertools.product(range(-20, 21), repeat=3)), dtype=np.float64)


def _brute_force_length(frac, B, continuous):
    """Shortest ``frac + n`` in Å across the polar directions, over a 41^3 box."""
    cart = (_BOX + frac) @ B.T
    if len(continuous):
        q, _ = np.linalg.qr(B @ continuous.T)
        cart = cart - (cart @ q) @ q.T
    return np.linalg.norm(cart, axis=1).min()


@pytest.mark.unit
@pytest.mark.parametrize("sg_name, cell_params", _OBLIQUE)
def test_pose_distance_is_the_shortest_image_in_oblique_cells(sg_name, cell_params):
    """The centroid shift is the minimum over the whole lattice, not nearby cells only."""
    cpu = torch.device("cpu")
    cell = Cell(list(cell_params), device=cpu)
    sg = SpaceGroup(sg_name, device=cpu)
    B = cell.fractional_matrix.numpy().astype(np.float64)
    shifts = sg.allowed_origin_shifts()
    continuous = shifts.continuous.numpy().astype(np.float64)
    same_rotation = [
        c + d
        for c in sg.centring_vectors().numpy().astype(np.float64)
        for d in shifts.discrete.numpy().astype(np.float64)
    ]
    eye = torch.eye(3, dtype=get_float_dtype())
    rng = np.random.default_rng(1)
    for frac in rng.random((12, 3)):
        position = torch.tensor(B @ frac, dtype=eye.dtype)
        _, dist = pose_distance(eye, torch.zeros_like(position), eye, position, cell, sg)
        expected = min(
            _brute_force_length(frac - t, B, continuous) for t in same_rotation
        )
        assert dist == pytest.approx(expected, abs=1e-3)


@pytest.mark.unit
@pytest.mark.parametrize("sg_name, cell_params", _OBLIQUE)
def test_equivalent_poses_reach_the_nearest_image_in_oblique_cells(
    sg_name, cell_params
):
    """Each pose has the smallest centroid distance, through an integer cell translation."""
    cpu = torch.device("cpu")
    cell = Cell(list(cell_params), device=cpu)
    sg = SpaceGroup(sg_name, device=cpu)
    B = cell.fractional_matrix.numpy().astype(np.float64)
    shifts = sg.allowed_origin_shifts()
    continuous = shifts.continuous.numpy().astype(np.float64)
    discrete = shifts.discrete.numpy().astype(np.float64)
    gen = torch.Generator().manual_seed(3)
    xyz = torch.randn(20, 3, generator=gen, dtype=get_float_dtype()) * 5.0
    xyz = xyz + torch.tensor([21.0, 33.0, 17.0], dtype=xyz.dtype)
    com_frac = np.linalg.solve(B, xyz.numpy().astype(np.float64).mean(axis=0))

    poses = equivalent_poses(xyz, cell, sg)
    assert len(poses) == sg.n_ops * len(discrete)
    for i, pose in enumerate(poses):
        image = (
            sg.matrices[pose.op_index].numpy() @ com_frac
            + sg.translations[pose.op_index].numpy()
        )
        expected = _brute_force_length(
            image + discrete[i % len(discrete)], B, continuous
        )
        assert pose.com_distance == pytest.approx(expected, abs=1e-3)
        assert torch.equal(pose.lattice_shift, pose.lattice_shift.round())
        moved = (xyz @ pose.rotation.T + pose.translation).mean(dim=0).numpy()
        total = image + pose.origin_shift.numpy() + pose.lattice_shift.numpy()
        np.testing.assert_allclose(moved, B @ total, atol=1e-3)


@pytest.mark.unit
def test_poses_are_consistent_in_a_cell_rounded_off_its_symmetry():
    """The centroid lands on the fractional operation's image although B R B^-1 is not rigid."""
    cpu = torch.device("cpu")
    cell = Cell([120.0, 120.2, 80.0, 90.0, 90.0, 120.0], device=cpu)
    sg = SpaceGroup("P 31 2 1", device=cpu)
    B = cell.fractional_matrix
    gen = torch.Generator().manual_seed(5)
    xyz = torch.randn(30, 3, generator=gen, dtype=get_float_dtype()) * 8.0
    xyz = xyz + torch.tensor([90.0, 70.0, 60.0], dtype=xyz.dtype)
    com = xyz.mean(dim=0)
    eye = torch.eye(3, dtype=xyz.dtype)
    for pose in equivalent_poses(xyz, cell, sg):
        image = sg.matrices[pose.op_index] @ (torch.linalg.inv(B) @ com)
        image = image + sg.translations[pose.op_index]
        exact = B @ (image + pose.origin_shift + pose.lattice_shift)
        moved = xyz @ pose.rotation.T + pose.translation
        assert torch.allclose(moved.mean(dim=0), exact, atol=1e-3)
        assert pose.com_distance == pytest.approx(float(exact.norm()), abs=1e-3)
        angle, dist = pose_distance(eye, com, pose.rotation, exact, cell, sg)
        assert angle < 1e-2
        assert dist < 1e-3


def _discrete_order(sg, gemmi_group):
    """``(n_discrete, n_continuous)`` from the determinantal divisors of ``I - R``.

    In a primitive basis the shifts solve ``(I - R) t in Z^3`` for all ``R``, so the
    stacked integer matrix's largest nonzero determinantal divisor counts the cosets
    and its rank deficit the polar directions. No candidate grid is involved.
    """
    primitive = np.array(gemmi_group.centred_to_primitive().rot) / gemmi.Op.DEN
    rot = sg.matrices.numpy()
    cen = sg.centring_vectors().numpy()
    for basis in (primitive, np.linalg.inv(primitive)):
        inverse = np.linalg.inv(basis)
        r = inverse @ rot @ basis
        if np.allclose(r, r.round(), atol=1e-6) and np.allclose(
            cen @ inverse.T, (cen @ inverse.T).round(), atol=1e-6
        ):
            break
    else:
        raise AssertionError("no primitive basis")
    rows = np.unique((np.eye(3) - r).round().astype(int).reshape(-1, 3), axis=0)
    rows = [row for row in rows if row.any()]
    for rank in (3, 2, 1):
        divisor = 0
        for picked in itertools.combinations(rows, rank):
            for cols in itertools.combinations(range(3), rank):
                minor = np.linalg.det(np.array(picked)[:, cols])
                divisor = math.gcd(divisor, round(minor))
        if divisor:
            return divisor, 3 - rank
    return 1, 3


@pytest.mark.unit
def test_allowed_origin_shifts_are_complete_in_every_tabulated_setting():
    """The coset count agrees with an exact integer count, and each shift keeps |F|."""
    rng = np.random.default_rng(0)
    xyz = rng.random((3, 3))
    hkl = rng.integers(-9, 10, (30, 3))
    for group in gemmi.spacegroup_table():
        sg = SpaceGroup(group, dtype=torch.float64, device=torch.device("cpu"))
        shifts = sg.allowed_origin_shifts()
        counts = (len(shifts.discrete), len(shifts.continuous))
        assert counts == _discrete_order(sg, group), group.xhm()

        rot, tran = sg.matrices.numpy(), sg.translations.numpy()

        def amplitudes(x):
            expanded = np.einsum("oij,nj->oni", rot, x) + tran[:, None, :]
            return np.abs(np.exp(2j * np.pi * (expanded @ hkl.T)).sum(axis=(0, 1)))

        reference = amplitudes(xyz)
        for shift in shifts.discrete.numpy():
            polar = rng.random(counts[1]) @ shifts.continuous.numpy()
            np.testing.assert_allclose(
                amplitudes(xyz + shift + polar), reference, atol=1e-9
            )


@pytest.mark.unit
def test_centring_vectors_keep_full_precision():
    """Thirds are stored to the group's dtype, not to the deduplication tolerance."""
    sg = SpaceGroup("R 3:H", dtype=torch.float64, device=torch.device("cpu"))
    thirds = sg.centring_vectors() * 3.0
    assert torch.allclose(thirds, thirds.round(), rtol=0.0, atol=1e-12)
