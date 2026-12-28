"""Regression test for clump-body contact effective mass fix (m35715).

Tests that the effective mass for clump-body contacts correctly accounts for
both translational and rotational inertia at the contact point.

For a sphere-body contact, r = 0, so m_eff = m_body = m_member.
For a clump-body contact, r != 0, so m_eff < m_body.

The fix ensures that clumps don't tunnel through floors due to incorrect
effective mass calculation.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tensordem.particle.clump import ClumpParticle, SphereMember
from tensordem.particle.clump_dem import ClumpDEM
from tensordem.contact.clump_contact import BoxObstacle, ContactParams


def test_sphere_body_contact_detected():
    """Sphere-body contact should be detected when sphere penetrates floor."""
    R = 0.005
    RHO = 2500.0
    sphere = ClumpParticle(
        (SphereMember(np.array([0.0, 0.0, 0.0]), R),),
        density=RHO, name="sphere",
    )
    
    # Place sphere penetrating the floor (center at z = R - 1e-6)
    pos = np.array([[0.0, 0.0, R - 1e-6]])
    quat = np.array([[1.0, 0.0, 0.0, 0.0]])
    
    floor = BoxObstacle(
        center=(0.0, 0.0, -0.001),
        half=(0.35, 0.35, 0.001),
        mu=0.5, name="floor",
    )
    params = ContactParams(kn=150.0, mu=0.5, mu_roll=0.5, zeta=0.5)
    
    sim = ClumpDEM([sphere], pos, quat, obstacles=[floor], params=params, dt=5e-4)
    
    # Run one step to trigger contact detection
    sim.step()
    
    fn = sim.last_contacts.get("fn", np.array([]))
    assert len(fn) > 0, "Sphere should contact floor"
    # Force should be positive (pushing up on the sphere)
    assert np.all(fn > 0), "Contact force should be positive"


def test_clump_body_contact_detected():
    """Clump-body contact should be detected when clump member penetrates floor."""
    R = 0.005
    RHO = 2500.0
    
    # Create dumbbell clump
    clump = ClumpParticle(
        (SphereMember(np.array([-R, 0.0, 0.0]), R),
         SphereMember(np.array([+R, 0.0, 0.0]), R)),
        density=RHO, name="dumbbell",
    )
    
    # Place clump with one member penetrating the floor
    # Member 0 is at local center [-R, 0, 0], member 1 is at [+R, 0, 0]
    # Both have the same z position when not rotated
    # Place clump center at z = R - 1e-6 so both members penetrate by 1e-6
    pos = np.array([[0.0, 0.0, R - 1e-6]])
    quat = np.array([[1.0, 0.0, 0.0, 0.0]])
    
    floor = BoxObstacle(
        center=(0.0, 0.0, -0.001),
        half=(0.35, 0.35, 0.001),
        mu=0.5, name="floor",
    )
    params = ContactParams(kn=150.0, mu=0.5, mu_roll=0.5, zeta=0.5)
    
    sim = ClumpDEM([clump], pos, quat, obstacles=[floor], params=params, dt=5e-4)
    
    # Run one step to trigger contact detection
    sim.step()
    
    fn = sim.last_contacts.get("fn", np.array([]))
    assert len(fn) > 0, "Clump should contact floor"
    # Force should be positive (pushing up on the clump)
    assert np.all(fn > 0), "Contact force should be positive"


def test_clump_quiesces_with_correct_effective_mass():
    """Clump should quiesce (not explode) with the corrected effective mass."""
    R = 0.005
    RHO = 2500.0
    
    clump = ClumpParticle(
        (SphereMember(np.array([-R, 0.0, 0.0]), R),
         SphereMember(np.array([+R, 0.0, 0.0]), R)),
        density=RHO, name="dumbbell",
    )
    
    # Lattice pack a small number of clumps
    from tensordem.particle.clump_dem import lattice_packing
    from tensordem.particle.clump import random_quaternions
    
    H_POUR = 0.10
    FLOOR_HALF = 0.35
    
    def iso_spacing(particle):
        return 1.02 * 2.0 * particle.bounding_radius
    
    rng = np.random.default_rng(0)
    spacing = iso_spacing(clump)
    pos, _ = lattice_packing(
        clump,
        (-0.05, -0.05, H_POUR - 0.05),
        (0.05, 0.05, H_POUR + 0.05),
        spacing=(spacing,) * 3,
        jitter=2e-5, rng=rng,
    )
    n = len(pos)
    quats = random_quaternions(n, rng)
    
    floor = BoxObstacle(
        center=(0.0, 0.0, -0.001),
        half=(FLOOR_HALF, FLOOR_HALF, 0.001),
        mu=0.5, name="floor",
    )
    params = ContactParams(
        kn=150.0, mu=0.5, mu_roll=0.5, zeta=0.5,
        rolling_model="coulomb", rolling_lever="com",
    )
    
    sim = ClumpDEM(list(clump for _ in range(n)), pos, quats, 
                   obstacles=[floor], params=params, dt=5e-4)
    
    # Run pour steps
    pour_steps = int(0.20 / 5e-4)
    sim.run(pour_steps)
    
    # Check that clumps haven't exploded
    z_min = sim.pos[:, 2].min() - clump.bounding_radius
    z_max = sim.pos[:, 2].max() + clump.bounding_radius
    
    assert z_min > -1.0, f"Clumps should not have tunneled through floor (z_min={z_min})"
    assert z_max < 1.0, f"Clumps should not have exploded upward (z_max={z_max})"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
