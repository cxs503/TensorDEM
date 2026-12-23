"""Regression test for TensorDEM elastic_limit_shear dilute regime fix.

Tests that phi=0.05 is allowed when allow_dilute=True, and that the
Bagnold exponent measurement works in the inertial regime.

Mission: m34863 (BENCH-DEM-SHEAR-CAMPBELL-R1-STRICT)
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

# The elastic_limit_shear.py is in the main worktree's src/tensordem/
# We need to add the main worktree's src to the path
_main_worktree = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_main_worktree / "src"))

from tensordem.elastic_limit_shear import (
    ElasticLimitShearCase,
    ElasticLimitShearError,
    build_configuration,
    simulate_plane_shear,
)


class TestDiluteRegimePhiFloor:
    """Test that allow_dilute=True lowers the phi floor to 0.01."""

    def test_phi_005_allowed_with_dilute(self):
        """phi=0.05 should be allowed when allow_dilute=True."""
        case = ElasticLimitShearCase(
            n_particles=400,
            solid_fraction=0.05,
            kn=10000.0,
            friction=0.5,
            shear_rate=1.0,
            strain_total=1.4,
            strain_average_from=0.7,
            seed=20261112,
            max_overlap_gate=0.05,
            contact_model="linear",
            allow_dilute=True,
        )
        assert case._phi_floor == 0.01
        assert case.coordination_gate == (0.0, 6.0)
        assert case.steady_gate == 1.0
        assert case.energy_gate == 0.80

    def test_phi_005_rejected_without_dilute(self):
        """phi=0.05 should be rejected when allow_dilute=False (default)."""
        with pytest.raises(ElasticLimitShearError, match="solid_fraction"):
            ElasticLimitShearCase(
                n_particles=400,
                solid_fraction=0.05,
                kn=10000.0,
                friction=0.5,
                shear_rate=1.0,
                strain_total=1.4,
                strain_average_from=0.7,
                seed=20261112,
                max_overlap_gate=0.05,
                contact_model="linear",
                allow_dilute=False,
            )

    def test_phi_010_allowed_with_dilute(self):
        """phi=0.01 should be the absolute floor."""
        case = ElasticLimitShearCase(
            n_particles=400,
            solid_fraction=0.01,
            kn=10000.0,
            friction=0.5,
            shear_rate=1.0,
            strain_total=1.4,
            strain_average_from=0.7,
            seed=20261112,
            max_overlap_gate=0.05,
            contact_model="linear",
            allow_dilute=True,
        )
        assert case._phi_floor == 0.01

    def test_phi_0005_rejected(self):
        """phi=0.005 should be rejected (below floor)."""
        with pytest.raises(ElasticLimitShearError, match="solid_fraction"):
            ElasticLimitShearCase(
                n_particles=400,
                solid_fraction=0.005,
                kn=10000.0,
                friction=0.5,
                shear_rate=1.0,
                strain_total=1.4,
                strain_average_from=0.7,
                seed=20261112,
                max_overlap_gate=0.05,
                contact_model="linear",
                allow_dilute=True,
            )


class TestDiluteRegimeSimulation:
    """Test that simulation runs and produces reasonable results at phi=0.05."""

    @pytest.fixture
    def case(self):
        return ElasticLimitShearCase(
            n_particles=400,
            solid_fraction=0.05,
            kn=10000.0,
            friction=0.5,
            shear_rate=1.0,
            strain_total=1.4,
            strain_average_from=0.7,
            seed=20261112,
            max_overlap_gate=0.05,
            contact_model="linear",
            allow_dilute=True,
        )

    def test_simulation_runs(self, case):
        """Simulation should complete without error."""
        cfg = build_configuration(case)
        res = simulate_plane_shear(case, cfg, verbose=False)
        assert res is not None
        assert "tau" in res
        assert "pressure" in res
        assert "gates" in res

    def test_gates_pass(self, case):
        """All gates should pass at phi=0.05, gdot=1.0."""
        cfg = build_configuration(case)
        res = simulate_plane_shear(case, cfg, verbose=False)
        assert res["gates"]["all"] is True
        assert res["gates"]["energy"] is True
        assert res["gates"]["overlap"] is True
        assert res["gates"]["steady"] is True
        assert res["gates"]["coordination"] is True

    def test_kinetic_stress_share_inertial(self, case):
        """Kinetic stress share should be >= 0.5 in inertial regime."""
        cfg = build_configuration(case)
        res = simulate_plane_shear(case, cfg, verbose=False)
        assert res["kinetic_stress_share"] >= 0.5

    def test_max_overlap_within_linear_band(self, case):
        """Max overlap should be < 0.05 (linear spring validity)."""
        cfg = build_configuration(case)
        res = simulate_plane_shear(case, cfg, verbose=False)
        assert res["max_overlap_ratio"] < 0.05

    def test_tau_positive(self, case):
        """Shear stress should be positive."""
        cfg = build_configuration(case)
        res = simulate_plane_shear(case, cfg, verbose=False)
        assert res["tau"] > 0

    def test_pressure_positive(self, case):
        """Pressure should be positive."""
        cfg = build_configuration(case)
        res = simulate_plane_shear(case, cfg, verbose=False)
        assert res["pressure"] > 0


class TestBagnoldExponent:
    """Test Bagnold exponent measurement at phi=0.05."""

    def test_exponent_within_tolerance(self):
        """Bagnold exponent should be within 15% of reference 2.0."""
        ref_n = 2.0
        tol = 0.15
        seed = 20261112
        phi = 0.05
        kn = 10000.0
        mu = 0.5
        n_particles = 400
        strain_from = 0.7
        strain_total = 1.4
        overlap_gate = 0.05

        results = []
        for gdot in [1.0, 2.0, 4.0]:
            case = ElasticLimitShearCase(
                n_particles=n_particles,
                solid_fraction=phi,
                kn=kn,
                friction=mu,
                shear_rate=gdot,
                strain_total=strain_total,
                strain_average_from=strain_from,
                seed=seed,
                max_overlap_gate=overlap_gate,
                contact_model="linear",
                allow_dilute=True,
            )
            cfg = build_configuration(case)
            res = simulate_plane_shear(case, cfg, verbose=False)
            if res["gates"]["all"]:
                results.append({
                    "shear_rate": gdot,
                    "tau": res["tau"],
                    "all_gates_passed": True,
                })

        assert len(results) >= 3, f"Need >= 3 gated points, got {len(results)}"

        g = np.array([p["shear_rate"] for p in results])
        t = np.array([p["tau"] for p in results])
        coeffs = np.polyfit(np.log(g), np.log(t), 1)
        n_bagnold = coeffs[0]

        rel_error = abs(n_bagnold - ref_n) / ref_n
        assert rel_error <= tol, f"n={n_bagnold:.3f}, rel_error={rel_error:.3f} > {tol}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
