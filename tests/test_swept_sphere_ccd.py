"""Tests for swept-sphere CCD module."""
import math
import sys
import os

import numpy as np
import pytest

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from tensordem.swept_sphere_ccd import (
    SweptSphereCCD,
    swept_sphere_collision,
    compute_detection_radius,
)


class TestSweptSphereCCD:
    """Tests for swept-sphere collision detection."""

    def test_already_overlapping(self):
        """Test collision detection when spheres are already overlapping."""
        pos_a = np.array([0.0, 0.0, 0.0])
        vel_a = np.array([0.0, 0.0, 0.0])
        radius_a = 1.0
        pos_b = np.array([0.5, 0.0, 0.0])
        vel_b = np.array([0.0, 0.0, 0.0])
        radius_b = 1.0
        dt = 1.0
        detection_radius = 2.0

        result = swept_sphere_collision(
            pos_a, vel_a, radius_a, pos_b, vel_b, radius_b, dt, detection_radius
        )

        assert result.collision is True
        assert result.time_of_impact == 0.0
        assert result.penetration_depth > 0.0

    def test_no_collision(self):
        """Test collision detection when spheres are far apart."""
        pos_a = np.array([0.0, 0.0, 0.0])
        vel_a = np.array([0.0, 0.0, 0.0])
        radius_a = 1.0
        pos_b = np.array([10.0, 0.0, 0.0])
        vel_b = np.array([0.0, 0.0, 0.0])
        radius_b = 1.0
        dt = 1.0
        detection_radius = 2.0

        result = swept_sphere_collision(
            pos_a, vel_a, radius_a, pos_b, vel_b, radius_b, dt, detection_radius
        )

        assert result.collision is False

    def test_swept_collision(self):
        """Test swept-sphere collision detection."""
        pos_a = np.array([0.0, 0.0, 0.0])
        vel_a = np.array([0.0, 0.0, 0.0])
        radius_a = 1.0
        pos_b = np.array([5.0, 0.0, 0.0])
        vel_b = np.array([-4.0, 0.0, 0.0])  # Faster velocity
        radius_b = 1.0
        dt = 1.0
        detection_radius = 6.0

        result = swept_sphere_collision(
            pos_a, vel_a, radius_a, pos_b, vel_b, radius_b, dt, detection_radius
        )

        assert result.collision is True
        assert 0.0 <= result.time_of_impact <= 1.0

    def test_detection_radius(self):
        """Test detection radius computation."""
        dx = 0.05
        detection_radius = compute_detection_radius(dx)
        expected = math.sqrt(3.0) / 2.0 * dx

        assert detection_radius == expected

    def test_detection_radius_min(self):
        """Test detection radius minimum."""
        dx = 1e-10
        detection_radius = compute_detection_radius(dx)
        expected = 1e-6  # min_radius

        assert detection_radius == expected


class TestConservationLedger:
    """Tests for conservation ledger."""

    def test_mass_conservation(self):
        """Test mass conservation in fragment replacement."""
        from tensordem.single_particle_crushing.fragment_replacement import (
            replace_parent_with_fragments,
        )

        parent_mass = 10.0
        parent_velocity = np.array([1.0, 0.0, 0.0])
        parent_radius = 0.5
        density = 1000.0
        n_fragments = 4
        min_diameter = 0.1

        replacement = replace_parent_with_fragments(
            parent_mass=parent_mass,
            parent_velocity=parent_velocity,
            parent_radius=parent_radius,
            density=density,
            n_fragments=n_fragments,
            min_diameter=min_diameter,
        )

        assert replacement.mass_error == 0.0
        assert replacement.mass_error_relative == 0.0

    def test_momentum_conservation(self):
        """Test momentum conservation in fragment replacement."""
        from tensordem.single_particle_crushing.fragment_replacement import (
            replace_parent_with_fragments,
        )

        parent_mass = 10.0
        parent_velocity = np.array([1.0, 0.0, 0.0])
        parent_radius = 0.5
        density = 1000.0
        n_fragments = 4
        min_diameter = 0.1

        replacement = replace_parent_with_fragments(
            parent_mass=parent_mass,
            parent_velocity=parent_velocity,
            parent_radius=parent_radius,
            density=density,
            n_fragments=n_fragments,
            min_diameter=min_diameter,
        )

        # Momentum error should be very small (numerical precision)
        assert replacement.momentum_error_norm < 1e-10

    def test_e_crush_non_negative(self):
        """Test that E_crush is non-negative."""
        from tensordem.single_particle_crushing.fragment_replacement import (
            replace_parent_with_fragments,
        )

        parent_mass = 10.0
        parent_velocity = np.array([1.0, 0.0, 0.0])
        parent_radius = 0.5
        density = 1000.0
        n_fragments = 4
        min_diameter = 0.1

        replacement = replace_parent_with_fragments(
            parent_mass=parent_mass,
            parent_velocity=parent_velocity,
            parent_radius=parent_radius,
            density=density,
            n_fragments=n_fragments,
            min_diameter=min_diameter,
        )

        assert replacement.e_crush >= 0.0

    def test_n_sub_blocks(self):
        """Test sub-block count computation."""
        from tensordem.single_particle_crushing.fragment_replacement import (
            compute_n_sub_blocks,
        )

        parent_diameter = 1.0
        min_diameter = 0.1
        n_sub_blocks = compute_n_sub_blocks(parent_diameter, min_diameter)

        assert n_sub_blocks == 1000  # (1.0 / 0.1)^3 = 1000


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
