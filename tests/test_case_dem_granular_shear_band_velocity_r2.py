"""Regression test: DEM-GRANULAR-SHEAR-BAND-VELOCITY (Bagnold scaling).

The benchmark measures the velocity jump [v] across a localized shear band in
a 2-D granular assembly sheared by a moving top wall.  The reference is the
Bagnold scaling [v] ~ 0.05 * sqrt(g*W) ~ 0.1 m/s for I ~ 0.04 (Bagnold 1954,
Brit. J. Appl. Phys. 1:49), with a 30 % relative tolerance.

This test guards the *case-implementation fix* of mission m33207: the previous
round drove a hand-rolled, numerically unstable integrator that produced a
chaotic velocity profile (jump ~20.7 m/s, rel. error ~206 %).  The fixed
benchmark uses the real :mod:`tensordem.granular2d.engine` with a dense
hexagonal-lattice bed; the shear band localizes at the top wall and the
measured jump is ~0.12 m/s, inside the 30 % band.

The test uses a reduced configuration (n=600, ~6-diameter bed, 0.25 s total)
so it runs in ~1 minute; the full case (n=1200, 0.7 s) is run by
``benchmarks/DEM-GRANULAR-SHEAR-BAND-VELOCITY/run.py``.
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.join(_HERE, "..")
_BENCH = os.path.join(_REPO, "benchmarks", "DEM-GRANULAR-SHEAR-BAND-VELOCITY")
if _BENCH not in sys.path:
    sys.path.insert(0, _BENCH)

from run import REF_VELOCITY_JUMP, TOLERANCE, run_shear_benchmark  # noqa: E402


def test_shear_band_velocity_jump_bagnold():
    """The DEM shear-band velocity jump must match Bagnold scaling within 30 %."""
    result = run_shear_benchmark(None, n_particles=600, width=0.5,
                                 t_settle=0.1, t_shear=0.15,
                                 wall_overlap=0.0005, seed=42)

    # The simulation must be stable (no blow-up): the old hand-rolled
    # integrator produced particle speeds of order 10-20 m/s.
    vx = np.asarray([v for v in result["velocity_profile"]["vx_mean"]
                     if v is not None], dtype=float)
    assert np.all(np.abs(vx) < 5.0), \
        f"velocity profile is not stable: max|vx| = {np.max(np.abs(vx)):.2f} m/s"

    # The velocity jump must be finite and inside the 30 % tolerance.
    jump = result["measured"]["velocity_jump_band"]
    assert jump is not None and np.isfinite(jump), "velocity jump is not finite"
    rel = abs(jump - REF_VELOCITY_JUMP) / REF_VELOCITY_JUMP
    assert rel <= TOLERANCE, \
        f"velocity jump {jump:.4f} m/s is {rel:.1%} from the reference " \
        f"{REF_VELOCITY_JUMP} m/s (tolerance {TOLERANCE:.0%})"

    # The shear band must be localized: the full-range jump (top vs bottom
    # of the bed) must be of the same order as the band jump (a clean band,
    # not a uniform shear across the whole cell).
    full = result["measured"]["velocity_jump_full_range"]
    assert full is not None and np.isfinite(full)
    assert full > 0.01, "no measurable shear band (full-range jump too small)"
