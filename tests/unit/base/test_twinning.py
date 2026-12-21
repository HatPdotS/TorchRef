"""Twin-law parsing, the twin-mate index, the twin mixture and free-set closure.

Pinned: the law parser returns the integer matrix and rejects non-lattice and
non-involutory operators; on a real hexagonal reflection list (6JZA, P6_2, law k,h,-l)
every found mate is the canonical image of ``T h``, the mate of the mate is the
reflection itself and a missing mate points at the reflection's own row; a law that
relates no two reflections, or breaks the crystal's symmetry, is refused; the mixture is exact at ``a = 0``, the identity on self-mapped
reflections and differentiable through both terms; a closed free set holds both members of every pair
and keeps every reflection that was free.
"""

import pytest
import torch

from torchref.base.reciprocal.twinning import (
    build_twin_index,
    close_free_set,
    parse_twin_law,
    twin_mix,
)

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def p62_data():
    from torchref import ROOT_TORCHREF
    from torchref.io import ReflectionData

    data = ReflectionData()
    data.load_mtz(f"{ROOT_TORCHREF}/tests/files/mtz/6JZA.mtz")
    return data


@pytest.mark.parametrize(
    "expr, rows",
    [
        ("h,-k,-h-l", [[1, 0, 0], [0, -1, 0], [-1, 0, -1]]),
        ("k,h,-l", [[0, 1, 0], [1, 0, 0], [0, 0, -1]]),
        (" -H , -K , L ", [[-1, 0, 0], [0, -1, 0], [0, 0, 1]]),
        ("-h,h+k,-l", [[-1, 0, 0], [1, 1, 0], [0, 0, -1]]),
    ],
)
def test_parse_twin_law(expr, rows):
    T = parse_twin_law(expr)
    assert T.tolist() == rows
    assert torch.equal(T @ T, torch.eye(3, dtype=T.dtype))


@pytest.mark.parametrize(
    "expr, match",
    [
        ("h,k", "three"),
        ("h,2k,l", "determinant"),
        ("k,l,h", "involution"),
        ("h,k,x", "signed sum"),
        ("h,,l", "signed sum"),
    ],
)
def test_parse_twin_law_rejects(expr, match):
    with pytest.raises(ValueError, match=match):
        parse_twin_law(expr)


def test_twin_index_maps_to_the_canonical_mate(p62_data):
    hkl, sg = p62_data.hkl, p62_data.spacegroup
    T = parse_twin_law("k,h,-l")
    ti = build_twin_index(hkl, T, sg)
    assert ti.found.float().mean() > 0.99

    canon, _, _, _ = sg.canonicalize_hkl(hkl.cpu() @ T.T.to(hkl.dtype), sort=False)
    found = ti.found.cpu()
    idx = ti.index.cpu().long()
    assert torch.equal(hkl.cpu()[idx][found], canon.to(hkl.dtype)[found])

    both = found & found[idx]
    assert torch.equal(idx[idx][both], torch.arange(len(hkl))[both])

    assert torch.equal(idx[~found], torch.arange(len(hkl))[~found])


def test_twin_index_rejects_unreduced_lists(p62_data):
    hkl = p62_data.hkl
    T = parse_twin_law("k,h,-l")
    with pytest.raises(ValueError, match="canonical ASU"):
        build_twin_index(-hkl, T, p62_data.spacegroup)
    with pytest.raises(ValueError, match="more than one row"):
        build_twin_index(torch.cat([hkl, hkl]), T, p62_data.spacegroup)


@pytest.mark.parametrize("law", ["h,k,l", "-h,-k,-l", "-h,-k,l", "h+k,-k,-l"])
def test_twin_index_rejects_laws_of_the_crystal(p62_data, law):
    """The identity, Friedel's law and P6_2's own twofold map every reflection onto an
    equivalent of itself; ``h+k,-k,-l`` is not in its Laue group 6/m and is accepted."""
    T = parse_twin_law(law)
    if law == "h+k,-k,-l":
        ti = build_twin_index(p62_data.hkl, T, p62_data.spacegroup)
        assert bool((ti.index.cpu() != torch.arange(len(ti.index))).any())
        return
    with pytest.raises(ValueError, match="not a twin law"):
        build_twin_index(p62_data.hkl, T, p62_data.spacegroup)


def test_twin_index_rejects_laws_that_break_the_symmetry():
    """``k,h,-l`` does not commute with a monoclinic twofold along ``b``."""
    from torchref import ROOT_TORCHREF
    from torchref.io import ReflectionData

    data = ReflectionData()
    data.load_mtz(f"{ROOT_TORCHREF}/tests/files/mtz/3VRJ.mtz")
    with pytest.raises(ValueError, match="different twin mates"):
        build_twin_index(data.hkl, parse_twin_law("k,h,-l"), data.spacegroup)


def test_twin_index_rejects_a_list_without_mates(p62_data):
    T = parse_twin_law("k,h,-l")
    ti = build_twin_index(p62_data.hkl, T, p62_data.spacegroup)
    index = ti.index.cpu()
    own = torch.arange(len(index))
    lower_half = p62_data.hkl[(index >= own).to(p62_data.hkl.device)]
    with pytest.raises(ValueError, match="unmeasured"):
        build_twin_index(lower_half, T, p62_data.spacegroup)


def test_twin_mix_exact_at_zero_and_identity_on_self_mapped(p62_data):
    ti = build_twin_index(p62_data.hkl, parse_twin_law("k,h,-l"), p62_data.spacegroup)
    I = torch.rand(len(ti.index), device=ti.index.device) * 100.0
    assert torch.equal(twin_mix(I, ti.index, 0.0), I)
    mixed = twin_mix(I, ti.index, 0.3)
    own = ti.found & (ti.index == torch.arange(len(I), device=I.device))
    assert own.any()
    assert torch.equal(mixed[own], I[own])
    stacked = twin_mix(torch.stack([I, 2 * I]), ti.index, 0.3)
    assert torch.allclose(stacked[1], 2 * mixed)


def test_twin_mix_gradcheck():
    g = torch.Generator().manual_seed(0)
    index = torch.tensor([3, 2, 1, 0, 4])
    I = torch.rand(5, generator=g, dtype=torch.float64, requires_grad=True)
    a = torch.tensor(0.27, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x, f: twin_mix(x, index, f), (I, a))


def test_close_free_set(p62_data):
    ti = build_twin_index(p62_data.hkl, parse_twin_law("k,h,-l"), p62_data.spacegroup)
    g = torch.Generator().manual_seed(3)
    free = (torch.rand(len(ti.index), generator=g) < 0.1).to(ti.found.device)
    split = free & ti.found & ~free[ti.index]
    assert split.float().mean() > 0.05

    closed = close_free_set(free, ti.index, ti.found)
    assert bool((closed | ~free).all())
    assert not bool((closed & ti.found & ~closed[ti.index]).any())
