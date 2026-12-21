"""Tests for IdentityKey: a cache key over objects compared by identity."""

import copy
import gc
import pickle

from torchref.utils import IdentityKey


class Source:
    """A stand-in for an object that is replaced, never edited."""


def test_a_key_matches_only_the_objects_it_was_built_from():
    """Equality is identity, member by member; None is a member that matches None;
    the empty key matches nothing."""
    a, b = Source(), Source()
    key = IdentityKey(a, None)
    assert key.matches(a, None)
    assert not key.matches(b, None)
    assert not key.matches(a, a)
    assert not key.matches(a)
    assert IdentityKey(None).matches(None)
    assert not IdentityKey().matches()


def test_a_key_holds_its_objects_weakly():
    """A key does not keep a replaced object alive, and matches nothing once it is
    gone -- not even an object allocated in its place."""
    a = Source()
    key = IdentityKey(a)
    del a
    gc.collect()
    assert not key.matches(Source())


def test_a_deep_copy_keys_the_copied_objects():
    """State deep-copied together with its source stays valid for the copy and is
    not valid for the original; a pickled key matches nothing."""
    a = Source()
    owner = {"source": a, "key": IdentityKey(a)}
    duplicate = copy.deepcopy(owner)
    assert duplicate["key"].matches(duplicate["source"])
    assert not duplicate["key"].matches(a)
    assert not pickle.loads(pickle.dumps(owner["key"])).matches(a)
