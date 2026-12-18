"""Regression test for DEM-CLUMP-REPOSE-ANGLE R2 (m32668).

R1 FAIL (m32468): clump repose angle 7.9 deg (ref 30 deg, rel err 73.6 %);
sphere baseline 0.09 deg (ref 22 deg, rel err 99.6 %).  Two defects were
identified:

1. **Release geometry is shape-dependent** (root cause of the wrong angles):
   ``release_box_for`` bisects the cubic box half-size to fit ``n_target``
   particles at a spacing proportional to particle size.  The clump
   (bounding radius 0.0238 m) gets a box 2.2x wider than the sphere
   (0.0111 m), so the clump block falls as a coherent wide slab (flat disc,
   7.9 deg) and the sphere block falls as a coherent narrow column (0.09
   deg).  Neither is a proper conical pile; the two shapes are released from
   different geometries (a confound).  This is the *physical* root cause and
   is documented in the R2 report; fixing it requires a new release protocol
   (out of scope for this round).

2. **Crash bug** (fixed in R2): when the measured angle is None/NaN (which
   happens when the pile is not a proper flank, e.g. the R1 sphere column),
   the verdict construction crashes with a ``TypeError`` (the f-string
   ``{clump_angle:.1f}`` does not accept None) instead of writing a proper
   FAIL verdict.  The R2 fix uses a ``_fmt`` helper that handles None/NaN
   gracefully.

This test guards defect 2: it fails with the R1 code (no ``_fmt`` helper,
crash on None/NaN) and passes with the R2 code.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks" / "DEM-CLUMP-REPOSE-ANGLE"))

import run as case  # noqa: E402


def test_fmt_handles_none():
    """_fmt must handle None (the R1 crash case)."""
    assert case._fmt(None) == "n/a"


def test_fmt_handles_nan():
    """_fmt must handle NaN (the R1 crash case)."""
    assert case._fmt(float("nan")) == "nan"


def test_fmt_handles_normal_float():
    """_fmt must format normal floats correctly."""
    assert case._fmt(30.0) == "30.00"
    assert case._fmt(0.736, pct=True) == "73.6%"

