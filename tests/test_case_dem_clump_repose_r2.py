"""Regression test for CASE-DEM-CLUMP-REPOSE R2 (m31746).

R1 FAIL (m31707): the 2-sphere dumbbell clump (R=1 mm, rho=2500 kg/m3) poured
from H=0.1 m gave a repose angle of 21.16 deg -- below the 25-35 deg literature
band (ref 30 deg, Ai et al. 2011).  Root cause: the case used the *default*
linear contact stiffness ``kn=150 N/m``, which is calibrated for cm-scale
grains.  For the R=1 mm case it gives

* impact penetration ``delta = v_impact / sqrt(kn/m_eff)`` ~ 26 % of R
  (v_impact = sqrt(2 g H) = 1.4 m/s), and
* pile-bottom penetration (weight of ~2500 grains above) ~ 170 % of R,

i.e. a "squishy" pile whose contacts are so deeply overlapped that the clump
shape effect (interlocking) is suppressed.

R2 fix: the case now uses ``kn=1e4 N/m`` (impact penetration ~3 % of R,
pile-bottom ~2.6 % of R -- the same order as the repo's other 1-mm clump
benchmarks, e.g. ``clump_shape_verification``), with ``dt=7e-6 s``
(~0.05 * contact period).

This test guards the *physical* consequence of the fix: a single 1-mm sphere
striking the floor at the case's impact velocity must not penetrate more than
5 % of its radius.  It fails with the R1 default (kn=150) and passes with the
R2 value (kn=1e4).  ``test_case_kn_is_above_the_squish_threshold`` is the
regression gate: it fails (cleanly) when the case does not carry the R2
stiffness.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks" / "CASE-DEM-CLUMP-REPOSE"))

from tensordem.particle.clump import single_sphere  # noqa: E402
from tensordem.particle.clump_dem import ClumpDEM  # noqa: E402
from tensordem.contact.clump_contact import BoxObstacle, ContactParams  # noqa: E402

import run as case  # noqa: E402

R = 1.0e-3                # m, member radius (case spec)
RHO = 2500.0              # kg/m3 (case spec)
H_POUR = 0.1              # m, release height (case spec)
G = 9.81
V_IMPACT = math.sqrt(2.0 * G * H_POUR)   # 1.4 m/s
PEN_TOL = 0.05            # max penetration as a fraction of R


def max_floor_penetration(kn: float, dt: float, n_steps: int = 2000) -> float:
    """Deepest the sphere's centre goes below the floor top (z=0), in m.

    A single 1-mm sphere is placed just touching the floor (centre at z=R)
    and given the case's impact velocity (downward).  The minimum centre z
    over ``n_steps`` is the impact penetration (positive = below the floor).
    """
    sphere = single_sphere(R, RHO)
    floor = BoxObstacle(center=(0.0, 0.0, -0.001),
                        half=(0.1, 0.1, 0.001))
    params = ContactParams(kn=kn, mu=0.5, mu_roll=0.3)
    sim = ClumpDEM([sphere], positions=np.array([[0.0, 0.0, R]]),
                    obstacles=[floor], params=params, dt=dt)
    sim.vel[0] = np.array([0.0, 0.0, -V_IMPACT])
    z_min = R
    for _ in range(n_steps):
        sim.step()
        z_min = min(z_min, float(sim.pos[0, 2]))
    return R - z_min          # penetration below the floor top (z=0)


def test_r1_default_kn_penetration_is_excessive():
    """R1 default (kn=150) penetrates ~26 % of R -- the FAIL mode."""
    pen = max_floor_penetration(kn=150.0, dt=5.0e-5)
    assert pen / R > PEN_TOL, (
        f"R1 default kn=150 should penetrate >{PEN_TOL:.0%} of R "
        f"(got {pen / R:.1%}); if this passes the R1 FAIL mode is gone"
    )


def test_r2_kn_penetration_is_bounded():
    """R2 fix (kn=1e4) penetrates <5 % of R -- the physical requirement."""
    pen = max_floor_penetration(kn=1.0e4, dt=7.0e-6)
    assert pen / R < PEN_TOL, (
        f"R2 kn=1e4 must keep impact penetration <{PEN_TOL:.0%} of R "
        f"(got {pen / R:.1%})"
    )


def test_case_has_r2_stiffness():
    """Regression gate: the case must carry the R2 stiffness (kn >= 1e4).

    Fails cleanly on the R1 branch (no ``KN`` constant / kn=150 default);
    passes on the R2 branch (``KN = 1e4``).
    """
    kn = getattr(case, "KN", None)
    assert kn is not None, (
        "case does not define KN -- R1 branch used the default kn=150, "
        "which is the squishy-contact FAIL mode"
    )
    assert kn >= 1.0e4, (
        f"case kn={kn} is below the 1e4 N/m squish threshold "
        f"for R=1 mm grains"
    )
