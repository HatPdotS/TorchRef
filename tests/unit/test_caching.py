"""Tests for the forward-result cache and its global on/off switch.

Covers ``CachedForwardMixin``'s cache-hit contract (previously only asserted through
``torch.allclose``, which passes with the cache both on and off), the
``torchref.config.caching`` flag that disables it, and the ``no_caching()`` context manager.
"""

import pytest
import torch
import torch.nn as nn

import torchref.config as cfg
from torchref.utils import CachedForwardMixin, ParameterFingerprint, no_caching


class _CountingModule(CachedForwardMixin, nn.Module):
    """Cached module that records how many times ``forward`` actually ran."""

    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.arange(3, dtype=torch.float32))
        self.n_forward = 0

    def forward(self, scale=2.0):
        self.n_forward += 1
        return self.p * scale


@pytest.fixture(autouse=True)
def restore_caching_flag():
    """Keep a test's flag mutations from leaking into the rest of the session."""
    previous = cfg.caching.value
    yield
    cfg.caching.value = previous


@pytest.fixture
def module():
    return _CountingModule()


# ---------------------------------------------------------------------------
# Caching enabled (the default)
# ---------------------------------------------------------------------------


def test_cache_hit_returns_the_same_object(module):
    cfg.caching.value = True

    first = module()
    second = module()

    assert second is first
    assert module.n_forward == 1


def test_default_is_enabled():
    assert cfg.caching.value is True
    assert cfg.get_caching_enabled() is True


def test_changed_argument_still_misses_while_enabled(module):
    cfg.caching.value = True

    first = module(scale=2.0)
    second = module(scale=3.0)

    assert second is not first
    assert module.n_forward == 2
    assert torch.allclose(second, module.p * 3.0)


def test_tensordict_assignment_invalidates_a_cached_forward():
    """A same-shape ``TensorDict`` assignment is a write the cache must see."""
    from torchref.utils import TensorDict

    class _StoreBacked(CachedForwardMixin, nn.Module):
        def __init__(self):
            super().__init__()
            self.store = TensorDict({"k": torch.zeros(3)})
            self.n_forward = 0

        def forward(self):
            self.n_forward += 1
            return self.store["k"] * 2.0

    cfg.caching.value = True
    module = _StoreBacked()
    module()

    module.store["k"] = torch.tensor([1.0, 2.0, 3.0])

    assert torch.equal(module(), torch.tensor([2.0, 4.0, 6.0]))
    assert module.n_forward == 2


def test_result_computed_without_grad_is_not_served_with_grad(module):
    cfg.caching.value = True

    with torch.no_grad():
        module()
    result = module()

    assert result.grad_fn is not None
    assert module.n_forward == 2


def test_unfreezing_a_parameter_recomputes(module):
    cfg.caching.value = True

    module.p.requires_grad_(False)
    module()
    module.p.requires_grad_(True)

    assert module().requires_grad
    assert module.n_forward == 2


def test_graph_carrying_result_is_still_served_without_grad(module):
    cfg.caching.value = True

    first = module()
    with torch.no_grad():
        second = module()

    assert second is first
    assert module.n_forward == 1


class _RowSum(CachedForwardMixin, nn.Module):
    def forward(self, hkl):
        return hkl.sum(dim=1)


def test_the_same_input_tensor_is_served_from_the_cache():
    cfg.caching.value = True
    model = _RowSum()
    hkl = torch.randint(0, 9, (50, 3), dtype=torch.int32)

    assert model(hkl) is model(hkl)


def test_a_new_input_tensor_misses_even_at_a_freed_tensors_address():
    """The allocator hands a freed tensor's address to the next allocation of a similar
    size, so an address-only key would serve the old input's result to the new one."""
    cfg.caching.value = True
    model = _RowSum()
    reused = 0
    for n in range(200, 300):
        old = torch.randint(0, 9, (n, 3), dtype=torch.int32)
        address = old.data_ptr()
        model(old)
        del old
        new = torch.randint(0, 9, (n - 1, 3), dtype=torch.int32)
        reused += new.data_ptr() == address
        torch.testing.assert_close(model(new), new.sum(dim=1))
    if reused == 0:
        pytest.skip("allocator never reused an address; the stale-key case was not hit")


def test_a_view_of_the_cached_input_is_a_different_input():
    cfg.caching.value = True
    model = _RowSum()
    hkl = torch.randint(0, 9, (50, 3), dtype=torch.int32)
    first = model(hkl)

    assert model(hkl.view(50, 3)) is not first


def test_relaying_out_the_cached_input_in_place_recomputes():
    """Assigning a strided view to ``.data`` keeps the object, address and version."""
    cfg.caching.value = True
    model = _RowSum()
    hkl = torch.randint(0, 9, (50, 3), dtype=torch.int32)
    model(hkl)
    hkl.data = hkl.data[::2]

    torch.testing.assert_close(model(hkl), hkl.sum(dim=1))


# ---------------------------------------------------------------------------
# ParameterFingerprint
# ---------------------------------------------------------------------------

_BASE = torch.arange(24, dtype=torch.int32).reshape(8, 3)
_COMPLEX = torch.tensor([1.0 + 2.0j, 3.0 - 4.0j])


@pytest.mark.parametrize(
    "a, b",
    [
        pytest.param(_BASE[:4], _BASE[::2], id="stride"),
        pytest.param(_BASE[:4], _BASE[4:], id="offset"),
        pytest.param(_BASE, _BASE.reshape(4, 6), id="shape"),
        pytest.param(_BASE, _BASE.view(torch.float32), id="dtype"),
        pytest.param(_COMPLEX, _COMPLEX.conj(), id="lazy_conjugate"),
        pytest.param(_COMPLEX.imag, _COMPLEX.conj().imag, id="lazy_negative"),
    ],
)
def test_fingerprint_separates_views_of_one_storage(a, b):
    """Each pair shares storage and element count but holds different values."""
    assert a.numel() == b.numel()
    assert not ParameterFingerprint([a]).matches([b])
    assert not ParameterFingerprint([b]).matches([a])


def test_fingerprint_matches_an_equal_view_and_tracks_in_place_edits():
    base = _BASE.clone()
    fingerprint = ParameterFingerprint([base[::2]])
    assert fingerprint.matches([base[::2]])
    base += 1
    assert not fingerprint.matches([base[::2]])


# ---------------------------------------------------------------------------
# Caching disabled
# ---------------------------------------------------------------------------


def test_disabled_recomputes_every_call(module):
    cfg.caching.value = False

    first = module()
    second = module()

    assert second is not first
    assert module.n_forward == 2
    assert torch.allclose(second, first)


def test_disabled_leaves_no_cached_output(module):
    cfg.caching.value = False

    module()

    assert getattr(module, "_fwd_cached_output", None) is None


def test_disabled_keeps_the_autograd_graph(module):
    cfg.caching.value = False

    module().sum().backward()

    assert module.p.grad is not None
    assert torch.allclose(module.p.grad, torch.full((3,), 2.0))


def test_recalc_is_consumed_while_disabled(module):
    cfg.caching.value = False

    # ``forward`` takes no ``recalc``; a leak through would raise TypeError.
    result = module(recalc=True)

    assert torch.allclose(result, module.p * 2.0)
    assert module.n_forward == 1


# ---------------------------------------------------------------------------
# Flipping the flag mid-life
# ---------------------------------------------------------------------------


def test_disabling_drops_an_existing_cached_result(module):
    cfg.caching.value = True
    cached = module()
    assert module._fwd_cached_output is cached

    cfg.caching.value = False
    recomputed = module()

    assert recomputed is not cached
    assert getattr(module, "_fwd_cached_output", None) is None


def test_reenabling_does_not_serve_a_pre_flip_result(module):
    cfg.caching.value = True
    stale = module()

    cfg.caching.value = False
    module()  # drops the cache

    # Mutate the parameter the way an optimizer step would.
    with torch.no_grad():
        module.p.add_(10.0)

    cfg.caching.value = True
    fresh = module()

    assert fresh is not stale
    assert torch.allclose(fresh, module.p * 2.0)


# ---------------------------------------------------------------------------
# no_caching()
# ---------------------------------------------------------------------------


def test_no_caching_disables_inside_and_restores_after(module):
    cfg.caching.value = True

    with no_caching():
        assert cfg.caching.value is False
        first = module()
        second = module()

    assert cfg.caching.value is True
    assert second is not first
    assert module.n_forward == 2


def test_no_caching_restores_on_exception():
    cfg.caching.value = True

    with pytest.raises(RuntimeError):
        with no_caching():
            raise RuntimeError("boom")

    assert cfg.caching.value is True


def test_no_caching_restores_a_previously_disabled_flag():
    cfg.caching.value = False

    with no_caching():
        assert cfg.caching.value is False

    assert cfg.caching.value is False


def test_no_caching_nests():
    cfg.caching.value = True

    with no_caching():
        with no_caching():
            assert cfg.caching.value is False
        assert cfg.caching.value is False

    assert cfg.caching.value is True


# ---------------------------------------------------------------------------
# Configuration surface
# ---------------------------------------------------------------------------


def test_env_unset_defaults_to_enabled(monkeypatch):
    monkeypatch.delenv("TORCHREF_CACHING", raising=False)

    assert cfg.CachingConfig().value is True


@pytest.mark.parametrize("raw", ["0", "false", "FALSE", "no", " off "])
def test_env_falsy_values_disable(monkeypatch, raw):
    monkeypatch.setenv("TORCHREF_CACHING", raw)

    assert cfg.CachingConfig().value is False


@pytest.mark.parametrize("raw", ["1", "true", "YES", "on"])
def test_env_truthy_values_enable(monkeypatch, raw):
    monkeypatch.setenv("TORCHREF_CACHING", raw)

    assert cfg.CachingConfig().value is True


def test_env_rejects_unrecognised_value(monkeypatch):
    """A typo must not silently switch caching off."""
    monkeypatch.setenv("TORCHREF_CACHING", "maybe")

    with pytest.raises(ValueError, match="TORCHREF_CACHING"):
        cfg.CachingConfig()


def test_setter_rejects_non_bool():
    with pytest.raises(TypeError):
        cfg.caching.value = 1


def test_repr_reports_the_value():
    cfg.caching.value = False

    assert repr(cfg.caching) == "CachingConfig(value=False)"
