"""The twinning options shared by the refinement CLIs.

Pinned: ``--twin-law`` followed by a law that starts with ``-`` is joined into one token
before argparse sees it, which otherwise takes the law for an option; and the option
checks refuse a fraction or estimate without a law, a fraction outside ``[0, 0.5]``, and
a target that cannot be twinned.
"""

import argparse

import pytest

from torchref.cli._common import add_twin_args, twin_args_error, twin_law_argv

pytestmark = pytest.mark.unit


def _parse(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", type=int)
    add_twin_args(parser)
    return parser.parse_args(twin_law_argv(argv))


@pytest.mark.parametrize("law", ["-h,-k,l", "-h-k,k,-l", "k,h,-l"])
def test_laws_parse_as_given(law):
    assert twin_law_argv(["-n", "2", "--twin-law", law]) == [
        "-n",
        "2",
        f"--twin-law={law}",
    ]
    assert _parse(["--twin-law", law, "-n", "2"]).twin_law == law


def test_option_checks():
    assert twin_args_error(_parse([]), False) is None
    assert "need --twin-law" in twin_args_error(
        _parse(["--refine-twin-fraction"]), True
    )
    assert "[0, 0.5]" in twin_args_error(
        _parse(["--twin-law", "-h,-k,l", "--twin-fraction", "0.7"]), True
    )
    assert "cannot be twinned" in twin_args_error(
        _parse(["--twin-law", "-h,-k,l"]), False
    )
    assert twin_args_error(_parse(["--twin-law", "-h,-k,l"]), True) is None
