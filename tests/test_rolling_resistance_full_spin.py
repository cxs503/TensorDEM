"""Regression test: rolling resistance must oppose the FULL relative spin.

Bug fixed (m35053): the engine computed the rolling-resistance spin as

    w_roll = w_rel - (w_rel . n) n

i.e. it removed the component of the relative spin *parallel* to the contact
normal.  A body spinning about the normal (a clump tumbling end-over-end on a
floor, or a sphere spinning in place) therefore felt **zero** rolling
resistance, so such spins were never arrested and the pile could not build up
the steeper free surface that rolling resistance is supposed to produce.

The rolling resistance must oppose the full relative spin ``w_rel`` (the body
rolls over the contact for any relative rotation, including spin about the
normal).  This test spins a settled sphere about the vertical axis (parallel to
the floor normal) and asserts the Coulomb rolling branch arrests the spin.

Before the fix: the spin was unchanged after one step (omega stayed at omega0),
so the first assertion failed.  After the fix: the spin is arrested within two
steps.
"""
from __future__ import annotations

import numpy as np
import pytest

from tensordem.particle.clump import single_sphere
from tensordem.particle.clump_dem import ClumpDEM
from tensordem.contact.clump_contact import BoxObstacle, ContactParams

R = 1.2e-3
DENSITY = 2500.0
OMEGA0 = 0.5


def _settled_sphere(model: str) -> ClumpDEM:
    p = single_sphere(R, DENSITY)
    floor = BoxObstacle(
        center=np.array([0.0, 0.0, -0.01]),
        half=np.array([0.02, 0.02, 0.01]),
    )
    sim = ClumpDEM(
        [p], [np.array([0.0, 0.0, 1.0 * R])],
        params=ContactParams(kn=150.0, mu=0.5, mu_roll=0.3,
                             rolling_model=model, rolling_lever="com"),
        dt=5e-5,
        obstacles=[floor],
    )
    for _ in range(200):  # settle onto the floor
        sim.step()
    return sim


def test_rolling_resistance_opposes_spin_about_normal():
    """A spin about the contact normal must be arrested by the Coulomb branch.

    The spin axis (vertical) is parallel to the floor normal, so the buggy
    ``w_rel - (w_rel.n)n`` projection gave zero rolling torque and the spin
    persisted.  The fixed law opposes the full spin and arrests it.
    """
    sim = _settled_sphere("coulomb")
    sim.omega[0] = np.array([0.0, 0.0, OMEGA0])
    w0 = float(np.linalg.norm(sim.omega[0]))
    assert w0 == pytest.approx(OMEGA0)

    sim.step()
    w1 = float(np.linalg.norm(sim.omega[0]))
    # one step of plastic rolling (Coulomb limit) must reduce the spin
    assert w1 < w0, (
        f"rolling resistance did not oppose a spin about the normal: "
        f"omega stayed {w1:.6f} (was {w0:.6f})"
    )
    sim.step()
    w2 = float(np.linalg.norm(sim.omega[0]))
    # then full stick: the spin is arrested
    assert w2 < 1e-12 * w0, f"spin not arrested after two steps: {w2:.3e}"


def test_rolling_resistance_opposes_tumbling_spin():
    """A spin with a normal-parallel component must still be resisted.

    A spin at 45 deg to the normal has both a rolling (normal-perpendicular)
    and a spin-about-normal component.  The buggy law only resisted the
    rolling component; the fixed law resists the full spin, so the delivered
    torque magnitude equals the Coulomb limit (plastic rolling) for a
    sufficiently large spin.
    """
    sim = _settled_sphere("coulomb")
    # spin at 45 deg to the vertical normal
    sim.omega[0] = np.array([OMEGA0 / np.sqrt(2.0), 0.0, OMEGA0 / np.sqrt(2.0)])
    w0 = float(np.linalg.norm(sim.omega[0]))
    sim.step()
    w1 = float(np.linalg.norm(sim.omega[0]))
    assert w1 < w0, (
        f"rolling resistance did not oppose a tumbling spin: "
        f"omega stayed {w1:.6f} (was {w0:.6f})"
    )
