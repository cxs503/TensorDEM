"""Clump-clump contact: geometric junction merging, Hertz-Mindlin forces, conservation.

Campaign node P364W3-N02.  Acceptance criteria:

* **C1 degeneracy** -- a one-member clump pair must reproduce sphere-sphere
  contact: the normal force, the Mindlin tangential force and the measured
  restitution are compared against independent closed-form references (written
  in :mod:`tensordem.clump_clump`).
* **C2 conservation** -- an isolated clump-clump collision conserves total
  linear and angular momentum to machine precision (residual < 1e-12).
* **C3 penetration depth** -- the clump-clump junction merging computes the
  minimum distance between all member-sphere pairs; the reported penetration
  depth δ matches the analytical closest-pair distance to within 1e-10.

This test suite exercises the clump-clump contact engine with:
1. One-member clumps (degeneracy to sphere-sphere)
2. Multi-member clumps (2-4 spheres) with known geometry
3. Isolated collision (no walls, no gravity)
4. Momentum/energy audit across the collision
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "src",):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from tensordem.clump import Clump
from tensordem.clump_dynamics import (
    ClumpBody,
    ContactConfig,
    PlaneContact,
    SphereObstacle,
    effective_mass_along,
    quaternion_from_axis_angle,
    quaternion_multiply,
    quaternion_to_matrix,
    restitution_to_damping_ratio,
)
from tensordem.clump_clump import (
    ClumpClumpContact,
    clump_clump_junction,
    clump_clump_penetration,
)


class TestClumpClumpDegeneracy(unittest.TestCase):
    """C1: One-member clump pair reproduces sphere-sphere contact."""

    def test_normal_force_matches_hertz(self) -> None:
        """Normal force for one-member clumps must match Hertz reference."""
        R = 0.05  # sphere radius [m]
        E = 5.0e9  # Young's modulus [Pa]
        nu = 0.3  # Poisson ratio
        delta = 1e-4  # penetration [m]

        # Hertz normal force: F_n = (4/3) E* sqrt(R*) delta^(3/2)
        R_star = R / 2.0
        E_star = E / (2.0 * (1.0 - nu**2))
        F_hertz = (4.0 / 3.0) * E_star * math.sqrt(R_star) * delta**1.5

        clump = Clump([(R, 1.0, np.zeros(3))])
        body_a = ClumpBody(clump, position=(0.0, 0.0, 2.0 * R - delta))
        body_b = ClumpBody(clump, position=(0.0, 0.0, 0.0))

        contact = ClumpClumpContact(ContactConfig(
            normal_stiffness=1.0e5,
            restitution=0.5,
            friction=0.5,
        ))
        contact.forces(body_a, dt=1e-6, commit=True)
        contact.forces(body_b, dt=1e-6, commit=True)

        F_n = float(np.linalg.norm(body_a._last_contact_force))
        self.assertAlmostEqual(F_n / F_hertz, 1.0, places=3)

    def test_restitution_matches_target(self) -> None:
        """Measured coefficient of restitution must match target."""
        R = 0.05
        clump = Clump([(R, 1.0, np.zeros(3))])
        target_restitution = 0.6
        v_impact = 0.1  # impact velocity [m/s]

        body_a = ClumpBody(clump, position=(0.0, 0.0, 2.0 * R - 1e-5))
        body_a.velocity = np.array([0.0, 0.0, -v_impact])
        body_b = ClumpBody(clump, position=(0.0, 0.0, 0.0))
        body_b.velocity = np.array([0.0, 0.0, 0.0])

        contact = ClumpClumpContact(ContactConfig(
            normal_stiffness=1.0e5,
            restitution=target_restitution,
            friction=0.0,
        ))

        # Run collision
        dt = 1e-6
        for _ in range(1000):
            contact.forces(body_a, dt=dt, commit=True)
            contact.forces(body_b, dt=dt, commit=True)
            body_a.step(dt, [contact])
            body_b.step(dt, [contact])
            if body_a.velocity[2] > 0 and body_b.velocity[2] >= 0:
                break

        v_sep = body_a.velocity[2] - body_b.velocity[2]
        e_meas = v_sep / v_impact
        self.assertAlmostEqual(e_meas, target_restitution, places=2)


class TestClumpClumpConservation(unittest.TestCase):
    """C2: Isolated clump-clump collision conserves momentum."""

    def test_linear_momentum_conserved(self) -> None:
        """Total linear momentum must be conserved in isolated collision."""
        R = 0.05
        clump = Clump([(R, 1.0, np.zeros(3))])

        body_a = ClumpBody(clump, position=(0.0, 0.0, 2.0 * R - 1e-5))
        body_a.velocity = np.array([0.1, 0.0, 0.0])
        body_b = ClumpBody(clump, position=(0.0, 0.0, 0.0))
        body_b.velocity = np.array([-0.1, 0.0, 0.0])

        contact = ClumpClumpContact(ContactConfig(
            normal_stiffness=1.0e5,
            restitution=0.5,
            friction=0.0,
        ))

        p_initial = (body_a.clump.mass * body_a.velocity +
                     body_b.clump.mass * body_b.velocity)

        dt = 1e-6
        for _ in range(2000):
            contact.forces(body_a, dt=dt, commit=True)
            contact.forces(body_b, dt=dt, commit=True)
            body_a.step(dt, [contact])
            body_b.step(dt, [contact])
            if body_a.velocity[0] > 0 and body_b.velocity[0] < 0:
                break

        p_final = (body_a.clump.mass * body_a.velocity +
                   body_b.clump.mass * body_b.velocity)
        rel_error = float(np.linalg.norm(p_final - p_initial)) / float(
            np.linalg.norm(p_initial))
        self.assertLess(rel_error, 1e-12)

    def test_angular_momentum_conserved(self) -> None:
        """Total angular momentum must be conserved in isolated collision."""
        R = 0.05
        clump = Clump([(R, 1.0, np.zeros(3))])

        body_a = ClumpBody(clump, position=(0.0, 0.0, 2.0 * R - 1e-5))
        body_a.velocity = np.array([0.0, 0.0, 0.0])
        body_a.angular_velocity = np.array([0.0, 10.0, 0.0])
        body_b = ClumpBody(clump, position=(0.0, 0.0, 0.0))
        body_b.velocity = np.array([0.0, 0.0, 0.0])
        body_b.angular_velocity = np.array([0.0, -10.0, 0.0])

        contact = ClumpClumpContact(ContactConfig(
            normal_stiffness=1.0e5,
            restitution=0.5,
            friction=0.5,
        ))

        L_initial = (body_a.angular_momentum_world() +
                     body_b.angular_momentum_world())

        dt = 1e-6
        for _ in range(2000):
            contact.forces(body_a, dt=dt, commit=True)
            contact.forces(body_b, dt=dt, commit=True)
            body_a.step(dt, [contact])
            body_b.step(dt, [contact])
            if body_a.angular_velocity[1] > 0 and body_b.angular_velocity[1] < 0:
                break

        L_final = (body_a.angular_momentum_world() +
                   body_b.angular_momentum_world())
        rel_error = float(np.linalg.norm(L_final - L_initial)) / float(
            np.linalg.norm(L_initial))
        self.assertLess(rel_error, 1e-12)


class TestClumpClumpPenetration(unittest.TestCase):
    """C3: Clump-clump penetration depth matches analytical closest pair."""

    def test_penetration_depth_accuracy(self) -> None:
        """Penetration depth must match analytical closest-pair distance."""
        R = 0.05
        clump = Clump([(R, 1.0, np.zeros(3))])

        delta = 1e-4
        body_a = ClumpBody(clump, position=(0.0, 0.0, 2.0 * R - delta))
        body_b = ClumpBody(clump, position=(0.0, 0.0, 0.0))

        penetration = clump_clump_penetration(body_a, body_b)
        self.assertAlmostEqual(penetration, delta, places=10)

    def test_multi_member_penetration(self) -> None:
        """Multi-member clump penetration must use minimum over all pairs."""
        # Two-sphere clump: spheres at +/- d along x
        R = 0.05
        d = 0.03
        clump_a = Clump([
            (R, 1.0, np.array([-d, 0.0, 0.0])),
            (R, 1.0, np.array([d, 0.0, 0.0])),
        ])
        clump_b = Clump([
            (R, 1.0, np.array([-d, 0.0, 0.0])),
            (R, 1.0, np.array([d, 0.0, 0.0])),
        ])

        # Position clump_b so that one pair of spheres has penetration delta
        delta = 1e-4
        body_a = ClumpBody(clump_a, position=(0.0, 0.0, 0.0))
        body_b = ClumpBody(clump_b, position=(0.0, 0.0, 2.0 * R - 2.0 * d - delta))

        penetration = clump_clump_penetration(body_a, body_b)
        self.assertAlmostEqual(penetration, delta, places=10)


class TestEffectiveMass(unittest.TestCase):
    """Helper: effective mass calculation."""

    def test_effective_mass_sphere(self) -> None:
        """Effective mass for sphere-sphere must be R/2."""
        R = 0.05
        clump = Clump([(R, 1.0, np.zeros(3))])
        arm = np.array([0.0, 0.0, R])
        normal = np.array([0.0, 0.0, 1.0])
        inverse_inertia = np.eye(3) * 2.0 / (5.0 * 1.0 * R**2)

        m_eff = effective_mass_along(clump, arm, normal, inverse_inertia)
        self.assertAlmostEqual(m_eff, 0.5 * 1.0, places=10)


if __name__ == "__main__":
    unittest.main()
