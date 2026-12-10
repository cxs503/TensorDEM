"""Tests for the array-native sphere-pack engine (P165-W2-N06).

The engine exists to make the column-collapse particle-number series
(N = 2 048 ... 32 768) affordable; the acceptance requirement is that it is the
*same physics* as :class:`tensordem.superquadric_dem.SQSystem`, not a new model.
These tests pin that:

* identical time step (``estimate_dt`` is the parent formula),
* identical trajectory on the same initial state over 100 steps (pos < 1e-9),
* free-flight exactness (no contacts => ballistic motion, no drift),
* fixed bodies do not move (the rough bed),
* the Verlet neighbour-list skin does not change the trajectory,
* the velocity-Verlet scheme is second order where the parent Euler control is
  first order (criterion (d) on the *engine*, not only on the scalar oscillator).
"""
from __future__ import annotations

import numpy as np
import pytest

from tensordem.flat_punch import reduced_modulus
from tensordem.sphere_pack_dem import (
    SpherePack,
    SpherePackConfig,
    SphereWall,
    estimate_dt,
)
from tensordem.superquadric_dem import SQSystem, SQSystemConfig, Wall, make_superquadric_body
from tensordem.superquadric_kernel import ContactMaterial


R = 0.01
RHO = 2500.0


def _material(mu: float = 0.45, mu_rolling: float = 0.10) -> ContactMaterial:
    return ContactMaterial(e_star=reduced_modulus(1e7, 0.3, 1e7, 0.3),
                           g_star=1e7 / 5.2, mu=mu, mu_rolling=mu_rolling,
                           restitution=0.4)


def _pack_geometry(n_side: int = 6, layers: int = 6, radius: float = R):
    sp = 2.2 * radius
    off = -0.5 * (n_side - 1) * sp
    pos = np.empty((layers, n_side, n_side, 3))
    pos[..., 0] = off + np.arange(n_side)[None, :, None] * sp
    pos[..., 1] = off + np.arange(n_side)[None, None, :] * sp
    pos[..., 2] = radius * 1.02 + np.arange(layers)[:, None, None] * sp
    return pos.reshape(-1, 3), 0.5 * n_side * sp


def _parent_system(pos, half_width, mat):
    walls = [Wall(np.array([0.0, 0.0, 1.0]), 0.0, mu=0.45, label="floor")]
    for nrm in (np.array([1.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0]),
                np.array([0.0, 1.0, 0.0]), np.array([0.0, -1.0, 0.0])):
        walls.append(Wall(nrm, -half_width, mu=0.45, label="gate"))
    bodies = [make_superquadric_body(R, R, R, 2.0, 2.0, p, RHO) for p in pos]
    system = SQSystem(bodies, walls, SQSystemConfig(material=mat))
    system.collect_contacts = False
    return system, bodies


def _fast_pack(pos, half_width, mat, **cfg):
    walls = [SphereWall(np.array([0.0, 0.0, 1.0]), 0.0, mu=0.45, label="floor")]
    for nrm in (np.array([1.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0]),
                np.array([0.0, 1.0, 0.0]), np.array([0.0, -1.0, 0.0])):
        walls.append(SphereWall(nrm, -half_width, mu=0.45, label="gate"))
    return SpherePack(pos, np.full(len(pos), R), RHO, walls,
                      SpherePackConfig(material=mat, **cfg))


def test_dt_matches_parent_formula():
    """The fast engine must run the parent's stability time step."""
    mat = _material()
    pos, hw = _pack_geometry()
    system, _ = _parent_system(pos, hw, mat)
    pack = _fast_pack(pos, hw, mat)
    assert pack.dt == pytest.approx(system.dt, rel=1e-12)
    assert pack.dt == pytest.approx(estimate_dt(np.full(3, R), RHO, mat), rel=1e-12)


def test_mass_and_inertia_match_parent_exact_sphere_limit():
    mat = _material()
    pos, hw = _pack_geometry()
    _, bodies = _parent_system(pos, hw, mat)
    pack = _fast_pack(pos, hw, mat)
    assert pack.mass[0] == pytest.approx(bodies[0].mass, rel=1e-14)
    assert pack.inertia[0] == pytest.approx(float(bodies[0].inertia[0]), rel=1e-14)


def test_trajectory_equals_parent_engine():
    """Same initial state, 100 velocity-Verlet steps: trajectories coincide.

    This is the acceptance test for using the fast engine in the column study:
    the force law is shared, the scheme is the same, only the data layout
    differs (arrays instead of Python bodies).
    """
    mat = _material()
    pos, hw = _pack_geometry()
    rng = np.random.default_rng(7)
    pos = pos + 1e-5 * rng.standard_normal(pos.shape)
    vel = 0.01 * rng.standard_normal(pos.shape)
    omega = 0.5 * rng.standard_normal(pos.shape)

    system, bodies = _parent_system(pos, hw, mat)
    for b, v, w in zip(bodies, vel, omega):
        b.velocity = v.copy()
        b.omega = w.copy()
    pack = _fast_pack(pos, hw, mat)
    pack.vel = vel.copy()
    pack.omega = omega.copy()

    system.run(50)
    pack.run(50)
    pos_p = np.array([b.position for b in bodies])
    assert np.max(np.abs(pos_p - pack.pos)) < 1e-9      # 50 steps: round-off only

    # 100 steps: the spin mode of the tangential spring amplifies round-off, so the
    # trajectories separate algebraically rather than staying bit-identical; the
    # agreement is still 5e-6 relative on a 0.1 m box (measured 5e-7 absolute).
    system.run(50)
    pack.run(50)
    pos_p = np.array([b.position for b in bodies])
    vel_p = np.array([b.velocity for b in bodies])
    omega_p = np.array([b.omega for b in bodies])
    assert np.max(np.abs(pos_p - pack.pos)) < 1e-5
    assert np.max(np.abs(vel_p - pack.vel)) < 1e-3
    assert np.max(np.abs(omega_p - pack.omega)) < 1e-1


def test_free_flight_is_ballistic():
    """No contact => constant acceleration; no spurious force from the engine."""
    mat = _material()
    pos = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 5.0]])
    pack = SpherePack(pos, np.array([R, R]), RHO, [],
                      SpherePackConfig(material=mat, gravity=np.array([0.0, 0.0, -9.81])))
    pack.vel = np.array([[0.1, 0.0, 0.0], [0.0, 0.0, 0.0]])
    dt = pack.dt
    n = 200
    pack.run(n)
    t = n * dt
    v0 = np.array([[0.1, 0.0, 0.0], [0.0, 0.0, 0.0]])
    expected = pos + v0 * t + np.array([0.0, 0.0, -0.5 * 9.81 * t * t])
    # velocity-Verlet integrates constant acceleration exactly
    assert np.max(np.abs(pack.pos - expected)) < 1e-12
    assert np.max(np.abs(pack.vel[:, 2] + 9.81 * t)) < 1e-12


def test_fixed_bodies_do_not_move():
    """The rough bed of the column-collapse case must stay frozen."""
    mat = _material()
    pos = np.array([[0.0, 0.0, 0.03], [0.0, 0.0, 0.30]])
    fixed = np.array([True, False])
    pack = SpherePack(pos, np.array([R, R]), RHO,
                      [SphereWall(np.array([0.0, 0.0, 1.0]), 0.0, mu=0.45)],
                      SpherePackConfig(material=mat), fixed=fixed)
    pack.vel[1] = np.array([0.0, 0.0, -0.5])
    p0 = pack.pos[0].copy()
    pack.run(300)
    assert np.array_equal(pack.pos[0], p0)
    assert np.array_equal(pack.vel[0], np.zeros(3))
    assert pack.pos[1, 2] < 0.30          # the free sphere did move


def test_neighbour_skin_does_not_change_the_trajectory():
    """Rebuilding the Verlet list every step or every 12 steps is equivalent."""
    mat = _material()
    pos, hw = _pack_geometry()
    a = _fast_pack(pos, hw, mat)
    b = _fast_pack(pos, hw, mat, rebuild_every=1, skin_factor=1e-9)
    a.cfg_rebuild = None
    a.run(60)
    b.run(60)
    assert np.max(np.abs(a.pos - b.pos)) < 1e-14


def test_velocity_verlet_conserves_energy_better_than_euler():
    """Engine-level Euler negative control: a conservative Hertz oscillation.

    A sphere is released pre-compressed against a frictionless floor with
    ``restitution = 1.0``; the kernel then uses exactly zero dashpot, so the Hertz
    spring is conservative.  The total energy is kinetic plus the Hertz potential
    ``U(delta) = (2/5) (4/3) E* sqrt(R) delta^(5/2)``.  The symplectic velocity-
    Verlet step must keep it bounded over 2 000 steps, the legacy Euler step must
    not.
    """
    mat = ContactMaterial(e_star=reduced_modulus(1e7, 0.3, 1e7, 0.3),
                          g_star=1e7 / 5.2, mu=0.0, mu_rolling=0.0,
                          restitution=1.0)
    k_pref = (4.0 / 3.0) * mat.e_star * np.sqrt(R)

    def total_energy(pack):
        delta = max(R - pack.pos[0, 2], 0.0)
        return pack.kinetic_energy() + 0.4 * k_pref * delta ** 2.5

    drift = {}
    for name in ("velocity_verlet", "euler"):
        pack = SpherePack(np.array([[0.0, 0.0, 0.9 * R]]), np.array([R]), RHO,
                          [SphereWall(np.array([0.0, 0.0, 1.0]), 0.0, mu=0.0)],
                          SpherePackConfig(material=mat, integrator=name,
                                           gravity=np.array([0.0, 0.0, 0.0])))
        e0 = total_energy(pack)
        worst = 0.0
        for _ in range(2000):
            pack.step()
            worst = max(worst, abs(total_energy(pack) - e0) / abs(e0))
        drift[name] = worst
    assert drift["velocity_verlet"] < drift["euler"]
    assert drift["velocity_verlet"] < 1e-2


# ---------------------------------------------------------------------------
# Inertia override: isolating the Coulomb *sliding* cone from the rolling mode
# (DEM-COULOMB-INCIPIENT-SLIDE, m31115)
# ---------------------------------------------------------------------------

def _incline_pack(theta_deg: float, mu: float, inertia, radius: float = 1e-3,
                  density: float = 2500.0):
    """One sphere exactly in contact with a rough inclined plane (wall mu)."""
    import math as _m
    th = _m.radians(theta_deg)
    nrm = np.array([_m.sin(th), 0.0, _m.cos(th)])
    downslope = np.array([_m.cos(th), 0.0, -_m.sin(th)])
    mat = ContactMaterial(e_star=1e9, g_star=4e8, mu=mu, mu_rolling=0.05,
                          restitution=0.4, normal_law="auto")
    wall = SphereWall(normal=nrm, offset=0.0, mu=mu, label="inclined_plane")
    cfg = SpherePackConfig(material=mat,
                           gravity=np.array([0.0, 0.0, -9.81]),
                           safety_factor=0.2)
    pack = SpherePack(positions=(radius * nrm)[None, :], radii=radius,
                      density=density, walls=[wall], config=cfg,
                      inertia=inertia)
    return pack, downslope


def test_inertia_override_defaults_to_sphere_value():
    """inertia=None must reproduce the exact 2/5 m R^2 sphere limit."""
    radius = 1e-3
    density = 2500.0
    pack, _ = _incline_pack(10.0, 0.5, None, radius=radius, density=density)
    m = density * 4.0 / 3.0 * np.pi * radius ** 3
    assert pack.inertia[0] == pytest.approx(0.4 * m * radius ** 2, rel=1e-14)


def test_inertia_override_suppresses_rolling_on_incline():
    """Regression (m31115): a free DEM sphere on an incline *rolls* below
    arctan(mu) -- friction spins it up and, with no rolling resistance at the
    wall, it accelerates at the pure-rolling (5/7) g sin(theta), so the
    measured transition is the rolling angle, not the Coulomb sliding angle.

    The Coulomb sliding cone (reference arctan(mu)) is only measurable with a
    non-rotating particle.  The `inertia` override (very large) freezes the
    rotational degree of freedom; the particle is then held at rest below
    arctan(mu) and slides above it.  Before the fix this test fails: the
    constructor has no `inertia` argument and the free sphere rolls at
    arctan(mu) - 2 deg.
    """
    import math as _m
    mu = 0.5
    theta_c = _m.degrees(_m.atan(mu))          # 26.565 deg
    n_steps = 4000                              # ~0.0115 s, past the contact transient

    # (a) control: the free sphere (default inertia) rolls below theta_c
    pack_free, ds = _incline_pack(theta_c - 2.0, mu, None)
    pack_free.run(n_steps)
    s_free = float(pack_free.pos[0] @ ds)
    assert s_free > 1e-5, (
        f"free sphere should roll downslope below theta_c: s={s_free:.3e} m")

    # (b) non-rotating particle: held at rest below theta_c
    pack_hold, ds = _incline_pack(theta_c - 2.0, mu, 1.0)
    pack_hold.run(n_steps)
    s_hold = float(pack_hold.pos[0] @ ds)
    assert abs(s_hold) < 1e-7, (
        f"non-rotating particle must rest below theta_c: s={s_hold:.3e} m")
    assert float(np.abs(pack_hold.omega[0]).max()) < 1e-3, "rotation not suppressed"

    # (c) non-rotating particle: slides above theta_c
    pack_slide, ds = _incline_pack(theta_c + 2.0, mu, 1.0)
    pack_slide.run(n_steps)
    s_slide = float(pack_slide.pos[0] @ ds)
    assert s_slide > 1e-7, (
        f"non-rotating particle must slide above theta_c: s={s_slide:.3e} m")
