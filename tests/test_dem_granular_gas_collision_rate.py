"""Regression test for DEM-GRANULAR-GAS-COLLISION-RATE benchmark (R2).

Tests that the collision frequency of a 2-D elastic granular gas matches
the kinetic theory prediction within tolerance.

Key fixes from R1:
1. Increased stiffness from kn=1000 to kn=10000 to improve soft-sphere → hard-sphere limit
2. Fixed unit conversion: nu_sim is in dimensionless units, compared to dimensionless reference
3. Increased steps to 500000 for better statistics

Reference: Kinetic theory for 2-D hard disks
    nu = 2 n d sqrt(pi theta)
    n = 1000 m^-2, d = 0.001 m, theta = 1 => nu = 3.544 s^-1
"""
import math
import sys
import pathlib

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tensordem import granular_gas as gg


class TestGranularGasCollisionRate:
    """Test collision frequency of 2-D elastic granular gas vs kinetic theory."""

    # Benchmark parameters
    N_PARTICLES = 1000
    DIM = 2
    RESTITUTION = 1.0
    KN = 10000.0
    DT_PER_CONTACT = 20.0
    THETA0 = 1.0
    STEPS = 500_000
    SAMPLE_EVERY = 500
    STOP_RATIO = 1e9
    SEED = 20261210
    PACKING = N_PARTICLES * math.pi * 0.25 / (1.0 / 0.001) ** 2

    # SI reference
    N_SI = 1000.0  # m^-2
    D_SI = 0.001   # m
    THETA_SI = 1.0  # m^2/s^2
    NU_REF_SI = 2.0 * N_SI * D_SI * math.sqrt(math.pi * THETA_SI)  # 3.544 s^-1

    # Dimensionless reference
    T_0 = 0.001  # s
    NU_REF_DIMLESS = NU_REF_SI * T_0  # 0.003544

    # Tolerance
    REL_TOL = 0.2

    def test_collision_frequency_matches_kinetic_theory(self):
        """Test that the per-particle collision frequency matches kinetic theory."""
        cfg = gg.GasConfig(
            dim=self.DIM,
            n_particles=self.N_PARTICLES,
            packing=self.PACKING,
            restitution=self.RESTITUTION,
            kn=self.KN,
            dt_per_contact=self.DT_PER_CONTACT,
            theta0=self.THETA0,
            steps=self.STEPS,
            sample_every=self.SAMPLE_EVERY,
            stop_ratio=self.STOP_RATIO,
            seed=self.SEED,
            record_velocity=True,
        )

        run = gg.simulate_cooling(cfg)

        # Per-particle collision frequency (dimensionless)
        # nu = 2 * impacts / (N * t) [factor 2 because each collision involves 2 particles]
        t_final = run.times[-1]
        impacts = run.impacts[-1]
        nu_sim = 2.0 * impacts / (self.N_PARTICLES * t_final)

        # Relative error vs dimensionless reference
        rel_error = abs(nu_sim - self.NU_REF_DIMLESS) / self.NU_REF_DIMLESS

        # Check that the relative error is within tolerance
        assert rel_error <= self.REL_TOL, (
            f"Collision frequency mismatch: nu_sim={nu_sim:.6f}, "
            f"nu_ref={self.NU_REF_DIMLESS:.6f}, rel_error={rel_error:.4f} "
            f"(tolerance={self.REL_TOL})"
        )

    def test_temperature_conserved_elastic_gas(self):
        """Test that temperature is conserved for elastic gas (restitution=1.0)."""
        cfg = gg.GasConfig(
            dim=self.DIM,
            n_particles=self.N_PARTICLES,
            packing=self.PACKING,
            restitution=self.RESTITUTION,
            kn=self.KN,
            dt_per_contact=self.DT_PER_CONTACT,
            theta0=self.THETA0,
            steps=self.STEPS,
            sample_every=self.SAMPLE_EVERY,
            stop_ratio=self.STOP_RATIO,
            seed=self.SEED,
            record_velocity=True,
        )

        run = gg.simulate_cooling(cfg)

        # Temperature should be conserved (within numerical error)
        theta0 = run.theta[0]
        theta_final = run.theta[-1]
        rel_change = abs(theta_final - theta0) / theta0

        assert rel_change < 0.05, (
            f"Temperature not conserved: theta0={theta0:.6f}, "
            f"theta_final={theta_final:.6f}, rel_change={rel_change:.4f}"
        )

    def test_knudsen_number_small(self):
        """Test that the Knudsen number is small (soft-sphere → hard-sphere limit)."""
        cfg = gg.GasConfig(
            dim=self.DIM,
            n_particles=self.N_PARTICLES,
            packing=self.PACKING,
            restitution=self.RESTITUTION,
            kn=self.KN,
            dt_per_contact=self.DT_PER_CONTACT,
            theta0=self.THETA0,
            steps=self.STEPS,
            sample_every=self.SAMPLE_EVERY,
            stop_ratio=self.STOP_RATIO,
            seed=self.SEED,
            record_velocity=True,
        )

        # Knudsen number should be small (< 0.1 for hard-sphere limit)
        knudsen = cfg.knudsen
        assert knudsen < 0.1, (
            f"Knudsen number too large: {knudsen:.4f} (need < 0.1 for hard-sphere limit)"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
