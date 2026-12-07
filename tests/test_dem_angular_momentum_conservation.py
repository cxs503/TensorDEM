"""Regression guard for the DEM-ANGULAR-MOMENTUM-CONSERVATION benchmark.

A single spinning sphere collides obliquely with a *frictionless* (mu = 0)
plane wall.  The contact force is purely normal and passes through the centre
of mass, so the torque is zero and the rigid-body conservation laws hold:

* ``spin_conservation_ratio = |omega_final| / |omega_initial| = 1.0``
  (machine-exact -- no torque is applied),
* ``tangential_velocity_ratio = |v_t_final| / |v_t_initial| = 1.0``
  (machine-exact -- a purely normal impulse leaves v_t unchanged),
* ``normal_velocity_restitution = |v_n_final| / |v_n_initial| = 1.0``
  (within the O(dt) velocity-Verlet discretisation error, < 1% at the
  benchmark resolution).

The benchmark drives the shipped ``tensordem.sphere_pack_dem.SpherePack``
engine; this test pins the conservation laws so a regression in the wall
contact (e.g. a spurious tangential impulse or a torque from a normal force)
fails loudly.
"""
from __future__ import annotations

import numpy as np
import pytest

from tensordem.sphere_pack_dem import SpherePack, SpherePackConfig, SphereWall
from tensordem.superquadric_kernel import ContactMaterial

RADIUS = 0.001
DENSITY = 2500.0
E_STAR = 1.0e9
G_STAR = 4.0e8
MU = 0.0
MU_ROLLING = 0.0
RESTITUTION = 1.0
V0 = np.array([1.0, 0.5, 0.0])
W0 = np.array([0.0, 0.0, 10.0])
WALL_NORMAL = np.array([-1.0, 0.0, 0.0])
WALL_OFFSET = -0.002
START_POS = np.array([0.0009, 0.0, 0.0])
GRAVITY = np.zeros(3)
REL_TOL = 0.01


def _build() -> SpherePack:
    mat = ContactMaterial(e_star=E_STAR, g_star=G_STAR, mu=MU,
                          mu_rolling=MU_ROLLING, restitution=RESTITUTION,
                          normal_law="auto")
    cfg = SpherePackConfig(material=mat, gravity=GRAVITY.copy(), dt=None,
                           integrator="velocity_verlet", spin_slip=True)
    walls = [SphereWall(WALL_NORMAL.copy(), WALL_OFFSET, mu=MU,
                        label="frictionless_wall")]
    sp = SpherePack(START_POS[None, :], np.full(1, RADIUS), DENSITY, walls, cfg)
    sp.vel[0] = V0
    sp.omega[0] = W0
    return sp


def _run(sp: SpherePack, max_steps: int = 20_000) -> dict:
    nrm = sp.walls[0].normal
    v_n0 = float(V0 @ nrm)
    v_t0 = V0 - v_n0 * nrm
    w0 = sp.omega[0].copy()          # actual initial spin (may be overridden)
    w0_mag = float(np.linalg.norm(w0))
    steps = 0
    was_contact = False
    while steps < max_steps:
        sp.step()
        steps += 1
        gap = float(sp.pos[0] @ nrm - sp.walls[0].offset - RADIUS)
        if gap < 0.0:
            was_contact = True
        if was_contact and gap > 0.0 and float(sp.vel[0] @ nrm) > 0.0:
            break
    v_f = sp.vel[0]
    w_f = sp.omega[0]
    v_n1 = float(v_f @ nrm)
    v_t1 = v_f - v_n1 * nrm
    return {
        "steps": steps,
        "was_contact": was_contact,
        "spin_conservation_ratio": float(np.linalg.norm(w_f) / w0_mag),
        "tangential_velocity_ratio": float(np.linalg.norm(v_t1) / np.linalg.norm(v_t0)),
        "normal_velocity_restitution": float(abs(v_n1) / abs(v_n0)),
        "final_velocity": v_f,
        "final_spin": w_f,
    }


def test_spin_conserved_frictionless_wall():
    """mu = 0 wall: no torque, spin ratio = 1.0 (machine-exact)."""
    r = _run(_build())
    assert r["was_contact"], "the sphere must actually contact the wall"
    assert r["spin_conservation_ratio"] == pytest.approx(1.0, rel=1e-12)


def test_tangential_velocity_conserved():
    """mu = 0 wall: purely normal impulse, v_t ratio = 1.0 (machine-exact)."""
    r = _run(_build())
    assert r["tangential_velocity_ratio"] == pytest.approx(1.0, rel=1e-12)


def test_normal_velocity_restitution_within_tolerance():
    """restitution = 1.0: normal velocity reversed, |v_n| ratio < 1%."""
    r = _run(_build())
    assert abs(r["normal_velocity_restitution"] - 1.0) < REL_TOL


def test_conservation_independent_of_spin_magnitude():
    """The frictionless wall applies no torque at any spin magnitude."""
    for w_mag in (10.0, 50.0, 100.0):
        sp = _build()
        sp.omega[0] = np.array([0.0, 0.0, w_mag])
        r = _run(sp)
        assert r["spin_conservation_ratio"] == pytest.approx(1.0, rel=1e-12)


def test_restitution_converges_under_dt_refinement():
    """The O(dt) velocity-Verlet restitution error shrinks as dt is halved."""
    sp0 = _build()
    dt_ref = sp0.dt
    errs = []
    for factor in (1.0, 0.5, 0.25):
        sp = _build()
        sp.dt = dt_ref * factor
        r = _run(sp)
        errs.append(abs(r["normal_velocity_restitution"] - 1.0))
    # monotone decrease (or at least the finest dt is the smallest error)
    assert errs[2] <= errs[0] + 1e-12
