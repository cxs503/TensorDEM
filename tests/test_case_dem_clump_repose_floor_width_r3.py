"""Regression test for DEM-CLUMP-REPOSE-ANGLE R3 (m32776): floor-width bug.

R2 (m32722) honest-FAIL: the release-block pour produced no measurable pile
(clump flat disc, sphere column).  R3 (m32776) switched the case to the
standard *lifted-box* repose protocol (``lifted_box_repose``) and found a
second, independent defect:

**Floor narrower than the box.**  ``heap_case`` builds the floor with the
default ``floor_half_x=0.10`` m.  When a caller passes a larger ``box_half_x``
(e.g. 0.15 m for the R=0.01 m clump of this case), the floor is *narrower*
than the box, so the particles at the box edges fall off the floor during the
lift and end up at ``z < 0`` (below the floor).  The ``measure_repose_angle``
then reads a spurious ``peak_height`` from ``z.max() - z.min()`` (the
below-floor particles inflate the pile height) and the pile is mis-measured
as a steep column (54.7 deg in the R3 diagnostic) instead of the true flat
spread.

R3 fix: ``heap_case`` now sizes the floor to be at least as wide as the box
(``floor_half_x = max(floor_half_x, box_half_x + 0.05)``), so no particle can
fall off the floor.  This test guards the *physical* consequence: after a
lifted-box run with a large box, every particle must be at ``z >= 0`` (above
the floor).  It fails with the R2 code (default floor 0.10 m < box 0.15 m,
particles at ``z < 0``) and passes with the R3 code.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tensordem.particle.clump import (  # noqa: E402
    ClumpParticle,
    SphereMember,
)
from tensordem.particle.clump_dem import (  # noqa: E402
    lifted_box_repose,
)
from tensordem.contact.clump_contact import ContactParams  # noqa: E402

R_CENTRAL = 0.01
R_SAT = 0.005
D_SAT = 0.015
RHO = 2650.0
MU = 0.4
ZETA = 0.5
KN = 1.0e6
DT = 1.0e-5
#: large box (box_half_x > the default floor_half_x=0.10) -- the R2 edge-fall case
BOX_HALF_X = 0.15
SLAB_HALF_Y = 0.0625
FILL_HEIGHT = 0.15
WALL_HEIGHT = 1.5
#: enough steps for the edge particles to flow out and fall off the floor
SETTLE = 2000
LIFT = 10000
TAIL = 5000


def make_clump() -> ClumpParticle:
    """3-satellite clump (case spec): 1 central R=0.01 + 3 satellites R=0.005."""
    return ClumpParticle(
        (SphereMember(np.array([0.0, 0.0, 0.0]), R_CENTRAL),
         SphereMember(np.array([D_SAT, 0.0, 0.0]), R_SAT),
         SphereMember(np.array([0.0, D_SAT, 0.0]), R_SAT),
         SphereMember(np.array([0.0, 0.0, D_SAT]), R_SAT)),
        density=RHO, name="clump-3sat",
    )


def test_no_particle_below_floor_large_box():
    """After a lifted-box run with a large box, no particle is at z < 0.

    Fails with the R2 code (default floor 0.10 m < box 0.15 m -> edge-fall,
    particles at z < 0); passes with the R3 floor-width fix.
    """
    params = ContactParams(kn=KN, mu=MU, mu_roll=0.2, zeta=ZETA,
                           rolling_model="coulomb", rolling_lever="com")
    res = lifted_box_repose(
        lambda: make_clump(), seed=0, params=params, dt=DT,
        box_half_x=BOX_HALF_X, slab_half_y=SLAB_HALF_Y,
        fill_height=FILL_HEIGHT, wall_height=WALL_HEIGHT,
        settle_steps=SETTLE, lift_steps=LIFT, tail_steps=TAIL,
    )
    pos = res["positions"]
    assert len(pos) > 0
    z_min = float(pos[:, 2].min())
    # the floor top is at z=0; a particle below it has fallen off the floor
    assert z_min >= -1e-6, (
        f"particle below the floor (z_min={z_min:.4f} m): the floor "
        f"(half-width {res['sim'].obstacles[0].half[0]:.3f} m) is narrower "
        f"than the box (half-width {BOX_HALF_X} m)"
    )
