"""Tests for the minke whale call-timing analysis."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "research" / "minke"))
confirm2 = pytest.importorskip("confirm2")
tracks = pytest.importorskip("tracks")


def test_split_cuts_on_time_reversal_and_long_waits():
    """File order separates whales."""
    rows = np.array(
        [[0, 0, 0], [300, 0.1, 0], [100, 0, 0], [400, 0, 0], [9000, 0, 0]], float
    )
    assert [len(t) for t in tracks.split(rows)] == [2, 2, 1]


def test_windows_count_from_arrival_not_emission():
    """At 45 km sound takes 30 s, so a call at 45 s is 15 s after arrival."""
    keep = np.array([True])
    w = confirm2.windows(
        np.array([15.0, 45.0]), np.array([0.0]), np.array([45.0]), keep
    )
    assert w.tolist() == [1.0, 1.0, 1.0]


def test_no_effect_in_unrelated_callers():
    """Independent regular callers give a ratio near 1."""
    rng = np.random.default_rng(0)
    seen = null = 0.0
    for _ in range(150):
        a, b = (np.cumsum(rng.normal(380, 60, 100)) for _ in range(2))
        km, keep = np.full(100, 40.0), np.ones(100, bool)
        seen += confirm2.windows(a, b, km, keep)[2]
        for _ in range(5):
            null += (
                confirm2.windows(a, confirm2.slid(b, 0, 38000, rng), km, keep)[2] / 5
            )
    assert seen / null == pytest.approx(1, abs=0.08)
