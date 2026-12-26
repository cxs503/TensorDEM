"""
Regression test: the column-collapse initial condition must not "explode".

Root cause (R3): the benchmark placed particles with a 1% overlap
(OVERLAP_FRACTION=0.01) so that the strict contact-detection inequality
(dist < r1+r2) fires. But a 1% overlap stores elastic energy
~ 0.5*k_n*overlap^2 per contact that is released in the first few steps as
a spurious initial "explosion" (max|v| ~ 16 m/s vs the physical ~0.8 m/s
free-fall velocity). That explosion inverts the L/H0-vs-A trend: short
columns (A<A_crit) appear to flow far, tall columns (A>A_crit) appear to
flow little.

Fix: reduce the overlap to 0.1% (OVERLAP_FRACTION=0.001). Contacts are still
detected (dist < r1+r2 holds, well above double-precision noise ~1e-16 m),
but the initial elastic energy is ~100x smaller, so the column collapses
smoothly.

This test FAILS with a 1% overlap (max|v| >> free-fall) and PASSES with a
0.1% overlap (max|v| ~ free-fall).
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from TensorDEM.core.particle import Particle
from TensorDEM.core.engine import DEMEngine

DIAMETER = 0.002
DENSITY = 2500.0
MU = 0.5
G = 9.81
E_PA = 1e8
DAMPING = 0.7
DT = 5e-6


def _build_column(engine, aspect, n_x, overlap):
    """Square-packed column of disks on the base y=0, with the given overlap."""
    w0 = n_x * DIAMETER
    h0 = aspect * w0
    spacing = DIAMETER * (1.0 - overlap)
    n_y = max(1, int(round(h0 / spacing)))
    x0 = -w0 / 2.0 + DIAMETER / 2.0
    y0 = DIAMETER / 2.0
    for i in range(n_x):
        for j in range(n_y):
            engine.add_particle(Particle(
                pid=len(engine.particles),
                x=x0 + i * spacing, y=y0 + j * spacing, z=0.0,
                radius=DIAMETER / 2.0, density=DENSITY, is_wall=False))
    return w0, h0, n_y


def _make_engine():
    return DEMEngine(dt=DT, damping=DAMPING, mu=MU, gravity=-G,
                     k_n_override=E_PA * DIAMETER * 0.5, base_y=0.0)


def _max_speed(engine):
    return max(abs(p.vx) + abs(p.vy) for p in engine.particles
               if not p.is_wall and p.radius > 0)


class TestNoInitialExplosion:
    def test_small_overlap_no_explosion(self):
        """With the fixed 0.1% overlap, the max speed after a short run must
        stay near the free-fall velocity (no spurious explosion)."""
        eng = _make_engine()
        _build_column(eng, aspect=1.0, n_x=6, overlap=0.001)  # fixed value
        # free-fall velocity from H0: sqrt(2*g*H0)
        h0 = 1.0 * 6 * DIAMETER
        v_ff = np.sqrt(2.0 * G * h0)
        for _ in range(2000):  # 0.01 s
            eng.step()
        v_max = _max_speed(eng)
        # Allow 3x the free-fall velocity (settling + flow), but NOT the
        # 16 m/s explosion (which is ~20x v_ff).
        assert v_max < 3.0 * v_ff, (
            f"initial explosion: max|v|={v_max:.3f} m/s >> 3*free-fall="
            f"{3*v_ff:.3f} m/s (overlap too large)")

    def test_large_overlap_explodes(self):
        """With the pre-fix 1% overlap, the column DOES explode (max|v| far
        exceeds the free-fall velocity). This documents the bug the fix
        addresses; it must keep failing if someone reverts the overlap."""
        eng = _make_engine()
        _build_column(eng, aspect=1.0, n_x=6, overlap=0.01)  # pre-fix value
        h0 = 1.0 * 6 * DIAMETER
        v_ff = np.sqrt(2.0 * G * h0)
        for _ in range(2000):  # 0.01 s
            eng.step()
        v_max = _max_speed(eng)
        # The 1% overlap produces a spurious explosion >> free-fall.
        assert v_max > 5.0 * v_ff, (
            f"expected explosion with 1% overlap, but max|v|={v_max:.3f} "
            f"m/s <= 5*free-fall={5*v_ff:.3f} m/s")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
