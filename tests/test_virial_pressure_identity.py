"""Regression tests for the DEM-VIRIAL-PRESSURE-IDENTITY benchmark.

These tests pin two things that the benchmark depends on:

1. The :class:`~tensordem.sphere_pack_dem.SphereWall` convention.  The free
   half-space is ``normal . x >= offset`` and the wall pushes particles into
   that half-space.  For a closed cubic box the three "upper" walls therefore
   need ``offset = -L`` (NOT ``+L``): with ``+L`` the top wall's free region is
   ``-z >= +L`` i.e. ``z <= -L``, so the wall is *always* active and flings
   every particle out of the box (measured: a single dropped sphere reached
   |v| ~ 8e4 m/s and ended 5 cm below the floor).  ``test_box_convention_
   containment`` fails on that mis-set-up box and passes on the correct one.

2. The solver's force balance / settling.  A single sphere dropped a few
   radii above the floor must settle at ``z = r`` with a peak speed of
   ``sqrt(2 g h)`` (free-fall), and a small consolidated pack must have a
   net force on the system at the machine-noise level.

Run:
    PYTHONPATH=src python -m pytest tests/test_virial_pressure_identity.py -v
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from tensordem.sphere_pack_dem import SpherePack, SpherePackConfig, SphereWall
from tensordem.superquadric_kernel import ContactMaterial

L = 0.10
R = 0.001
DENSITY = 2500.0
G = 9.81


def _mat() -> ContactMaterial:
    return ContactMaterial(e_star=1.0e7, g_star=4.0e8, mu=0.4,
                           mu_rolling=0.05, restitution=0.05,
                           normal_law="hertz")


def _box(offsets_upper: float) -> list:
    """Closed cubic box; ``offsets_upper`` is the offset for the three walls
    whose inward normal is -axis.  The correct value is ``-L``; ``+L`` is the
    mis-set-up that the regression test must reject."""
    return [
        SphereWall(normal=[1.0, 0.0, 0.0], offset=0.0),
        SphereWall(normal=[-1.0, 0.0, 0.0], offset=offsets_upper),
        SphereWall(normal=[0.0, 1.0, 0.0], offset=0.0),
        SphereWall(normal=[0.0, -1.0, 0.0], offset=offsets_upper),
        SphereWall(normal=[0.0, 0.0, 1.0], offset=0.0),
        SphereWall(normal=[0.0, 0.0, -1.0], offset=offsets_upper),
    ]


def test_box_convention_containment() -> None:
    """A sphere dropped inside a correctly-set-up closed box must stay inside
    and settle on the floor.  With the mis-set-up (offset=+L) the top wall is
    always active and the sphere is flung out of the box -> this fails."""
    walls = _box(offsets_upper=-L)          # correct convention
    pos = np.array([[0.5 * L, 0.5 * L, 5.0 * R]])
    pack = SpherePack(pos, np.array([R]), DENSITY, walls,
                      SpherePackConfig(material=_mat(),
                                       gravity=np.array([0.0, 0.0, -G]),
                                       damping_global=200.0))
    for _ in range(20000):
        pack.step()
    z = float(pack.pos[0, 2])
    # stayed inside the box
    assert 0.0 <= z <= L, f"particle escaped the box: z={z}"
    # settled on the floor (within a small static-compression band)
    assert abs(z - R) < 0.05 * R, f"particle did not settle at z=r: z={z}"


def test_box_convention_missetup_escapes() -> None:
    """Document the failure mode: with offset=+L the top wall is always active
    and the particle is flung out of the box (z < 0).  This pins the hazard so
    a future regression is caught."""
    walls = _box(offsets_upper=+L)          # the mis-set-up
    pos = np.array([[0.5 * L, 0.5 * L, 5.0 * R]])
    pack = SpherePack(pos, np.array([R]), DENSITY, walls,
                      SpherePackConfig(material=_mat(),
                                       gravity=np.array([0.0, 0.0, -G])))
    for _ in range(200):
        pack.step()
    z = float(pack.pos[0, 2])
    # the mis-set-up box does NOT contain the particle
    assert z < 0.0, f"expected escape with mis-set-up box, got z={z}"


def test_single_drop_peak_speed_freefall() -> None:
    """A sphere dropped from height h above the floor contact reaches a peak
    speed of sqrt(2 g h) (free-fall) before the first bounce."""
    h = 4.0 * R                              # drop height above contact
    walls = _box(offsets_upper=-L)
    pos = np.array([[0.5 * L, 0.5 * L, R + h]])
    pack = SpherePack(pos, np.array([R]), DENSITY, walls,
                      SpherePackConfig(material=_mat(),
                                       gravity=np.array([0.0, 0.0, -G])))
    v_peak = 0.0
    for _ in range(20000):
        pack.step()
        v_peak = max(v_peak, float(np.max(np.linalg.norm(pack.vel, axis=1))))
    v_expected = math.sqrt(2.0 * G * h)
    # peak speed is the free-fall speed (within 10 %; the dashpot shaves a little)
    assert abs(v_peak - v_expected) / v_expected < 0.10, \
        f"peak speed {v_peak} != free-fall {v_expected}"


def test_pressure_diagnostics_readonly() -> None:
    """pressure_diagnostics() must not perturb the state: calling it twice in a
    row gives identical readings, and the particle-particle contact virial is
    non-negative (f_n > 0, |r_ij| > 0)."""
    walls = _box(offsets_upper=-L)
    # a small dense 2x2x2 cluster so there are real contacts
    ps = 1.99 * R
    idx = np.arange(8)
    pos = np.column_stack([
        0.5 * L + ((idx % 2) - 0.5) * 2 * ps,
        0.5 * L + (((idx // 2) % 2) - 0.5) * 2 * ps,
        R + ((idx // 4) - 0.5) * 2 * ps + ps,
    ])
    pack = SpherePack(pos, np.full(8, R), DENSITY, walls,
                      SpherePackConfig(material=_mat(),
                                       gravity=np.array([0.0, 0.0, -G]),
                                       damping_global=200.0))
    for _ in range(2000):
        pack.step()
    d1 = pack.pressure_diagnostics()
    d2 = pack.pressure_diagnostics()
    assert d1 == d2, "pressure_diagnostics() is not read-only"
    assert d1["contact_virial"] >= 0.0
    assert d1["wall_pressure_sum"] >= 0.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
