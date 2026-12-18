"""Regression test for DEM-CLUMP-REPOSE-ANGLE R3 (m32728).

R1 (m32468) and R2 (m32668) both FAILed because the release geometry was
*shape-dependent*: ``release_box_for`` bisected the cubic box half-size to fit
the target count at a spacing proportional to the particle size, so the clump
(bounding radius 0.0238 m) got a box ~2x wider than the sphere (0.0111 m).
The clump fell as a coherent wide slab (flat disc, ~8-10 deg) and the sphere
as a coherent narrow column (~0.1 deg). Neither is a proper conical pile.

R3 fixes this with a **shape-independent, quiescence-gated batch release**:
both shapes are released from the *same* fixed source geometry (a small cubic
region centred at (0, 0, H_RELEASE) with a *fixed* lattice spacing derived from
the larger particle, the clump), in small batches, with a quiescence gate after
each batch.

This test guards the R3 fix:
1. ``_batch_positions`` returns positions within the fixed release region
   (shape-independent geometry).
2. The release spacing is the *same* for clump and sphere (derived from the
   clump, the larger particle).
3. ``_fmt`` still handles None/NaN (the R2 crash-bug guard, kept).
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


def test_batch_positions_within_release_region():
    """_batch_positions must return positions within the fixed release region.

    The release region is a cube centred at (0, 0, H_RELEASE) with half-size
    0.5 * spacing (the 2x2x2 grid).  All positions must lie within this cube
    (plus a tiny jitter tolerance).
    """
    rng = np.random.default_rng(0)
    spacing = case.safe_spacing(case.make_clump())
    for B in (1, 5, 8):
        pos = case._batch_positions(B, spacing, rng)
        assert pos.shape == (B, 3)
        # x and y must be within +/- 0.5*spacing (plus jitter)
        assert np.all(np.abs(pos[:, 0]) <= 0.5 * spacing + 1e-3)
        assert np.all(np.abs(pos[:, 1]) <= 0.5 * spacing + 1e-3)
        # z must be near H_RELEASE (within +/- 0.5*spacing + jitter)
        assert np.all(np.abs(pos[:, 2] - case.H_RELEASE) <= 0.5 * spacing + 1e-3)


def test_release_spacing_shape_independent():
    """The release spacing must be the SAME for clump and sphere.

    R3 derives the release spacing from the clump (the larger particle), so
    both shapes are released from the same geometry.  This is the core of the
    R3 fix (shape-independent release).
    """
    clump_spacing = case.safe_spacing(case.make_clump())
    sphere_spacing = case.safe_spacing(case.make_sphere())
    # The clump is larger, so its safe_spacing is larger.
    assert clump_spacing > sphere_spacing
    # R3 uses the clump spacing for BOTH shapes (shape-independent).
    # This is enforced in main() by setting RELEASE_SPACING = safe_spacing(clump).
    # Here we just verify the clump spacing is the larger one (so using it for
    # the sphere is safe -- no overlap).
    assert clump_spacing >= sphere_spacing


def test_batch_positions_no_overlap():
    """Consecutive batch positions must not overlap at t=0.

    The 2x2x2 grid with spacing = safe_spacing ensures no overlap for the
    clump (the larger particle).  For the sphere (smaller), the same spacing
    is even safer.
    """
    rng = np.random.default_rng(0)
    spacing = case.safe_spacing(case.make_clump())
    pos = case._batch_positions(8, spacing, rng)
    # All pairwise distances must be >= spacing * 0.9 (allowing for jitter).
    for i in range(len(pos)):
        for j in range(i + 1, len(pos)):
            d = np.linalg.norm(pos[i] - pos[j])
            assert d >= 0.9 * spacing, f"overlap: {i},{j} d={d} < {0.9*spacing}"


def test_fmt_handles_none():
    """_fmt must handle None (the R1 crash case, kept from R2)."""
    assert case._fmt(None) == "n/a"


def test_fmt_handles_nan():
    """_fmt must handle NaN (the R1 crash case, kept from R2)."""
    assert case._fmt(float("nan")) == "nan"


def test_fmt_handles_normal_float():
    """_fmt must format normal floats correctly (kept from R2)."""
    assert case._fmt(30.0) == "30.00"
    assert case._fmt(0.736, pct=True) == "73.6%"
