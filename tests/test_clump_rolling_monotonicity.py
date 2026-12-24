#!/usr/bin/env python3
"""Regression test: DEM clump repose angle increases monotonically with mu_roll.

Verifies the fix in clump_dem.py where rolling resistance torque was incorrectly
applied to the full relative angular velocity (including spinning), causing
artificial damping of tumbling modes and non-monotonic pile angles at high mu_roll.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tensordem.particle.clump import ClumpParticle, SphereMember, random_quaternions
from tensordem.particle.clump_dem import ClumpDEM
from tensordem.contact.clump_contact import BoxObstacle, ContactParams


class TestClumpRollingMonotonicity(unittest.TestCase):
    """Check that repose angle is non-decreasing with mu_roll for dumbbell clumps."""

    def setUp(self):
        R = 1.0e-3
        RHO = 2500.0
        self.factory = lambda: ClumpParticle(
            (SphereMember(np.array([-R, 0.0, 0.0]), R),
             SphereMember(np.array([+R, 0.0, 0.0]), R)),
            density=RHO, name="dumbbell",
        )
        self.floor = BoxObstacle(center=(0.0, 0.0, -0.001),
                                 half=(0.15, 0.15, 0.001), mu=0.5, name="floor")
        self.params_base = ContactParams(kn=1.0e4, mu=0.5, mu_roll=0.0,
                                         rolling_model="coulomb", rolling_lever="com")
        self.dt = 7.0e-6
        self.n_particles = 80
        self.max_steps = 30000

    def _run_pile(self, mu_roll):
        p = self.factory()
        sp = 1.02 * 2.0 * p.bounding_radius
        pos, quats = [], []
        # Simple lattice fill in a narrow column
        z0, h_col = 7.5 * 2.0 * R, 20.0 * 2.0 * R
        w = 0.002
        rng = np.random.default_rng(20261224)
        count = 0
        while count < self.n_particles:
            x = rng.uniform(-w/2, w/2)
            y = rng.uniform(-w/2, w/2)
            z = rng.uniform(z0, z0 + h_col)
            pos.append([x, y, z])
            count += 1
        pos = np.array(pos)
        quats = random_quaternions(self.n_particles, rng)
        params = self.params_base.copy(mu_roll=mu_roll)
        sim = ClumpDEM([self.factory()]*self.n_particles, pos, quats,
                       obstacles=[self.floor], params=params, dt=self.dt)
        # Run
        for _ in range(self.max_steps // 1000):
            sim.run(1000)
            if sim.velocity_spread()["mean_speed"] < 0.01:
                break
        # Measure angle (simple: max z / max r)
        z = sim.pos[:, 2] - sim.pos[:, 2].min()
        r = np.hypot(sim.pos[:, 0], sim.pos[:, 1])
        if r.max() <= 0:
            return 0.0
        return np.degrees(np.arctan(z.max() / r.max()))

    def test_monotonicity(self):
        angles = []
        for mu in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
            ang = self._run_pile(mu)
            angles.append(ang)
            print(f"mu_roll={mu:.1f} -> angle={ang:.2f} deg")
        # Check monotonicity (allow small numerical noise)
        for i in range(1, len(angles)):
            self.assertGreaterEqual(angles[i], angles[i-1] - 1.0,
                                    f"Angle dropped from {angles[i-1]:.1f} to {angles[i]:.1f} deg "
                                    f"at mu_roll={0.2*i}")
        # Check reachability
        in_band = any(25.0 <= a <= 35.0 for a in angles)
        self.assertTrue(in_band, f"No angle in [25, 35] deg band. Angles: {angles}")


if __name__ == "__main__":
    unittest.main()
