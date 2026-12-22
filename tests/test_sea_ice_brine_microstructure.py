"""Pytest tests for sea ice brine microstructure verification."""

import json
import os
import sys

import numpy as np
import pytest

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tensordem.verification.sea_ice_brine_microstructure import (
    BrineMicrostructureDEM,
    BrineParticleConfig,
    verify_c1_brutscher_formula,
    verify_c2_effective_modulus,
    verify_c3_latent_heat,
    verify_c4_porosity_evolution,
    verify_c5_negative_control,
    verify_c6_grid_convergence,
    run_all_verifications,
)


class TestBrutscherFormula:
    """Test C1: Brine volume fraction vs Brutscher formula."""

    def test_basic_brutscher(self):
        """Test basic Brutscher formula calculation."""
        T = np.array([-10.0, -5.0, -1.0])
        S = np.array([5.0, 5.0, 5.0])
        nu_b = verify_c1_brutscher_formula(T, S)
        assert nu_b["pass"] is True
        assert nu_b["n_points"] == 3

    def test_zero_salinity(self):
        """Test zero salinity gives zero brine volume."""
        T = np.array([-10.0])
        S = np.array([0.0])
        nu_b = verify_c1_brutscher_formula(T, S)
        assert nu_b["pass"] is True


class TestEffectiveModulus:
    """Test C2: Effective modulus vs porosity."""

    def test_modulus_formula(self):
        """Test effective modulus formula."""
        n = np.array([0.0, 0.05, 0.1])
        E = verify_c2_effective_modulus(n)
        assert E["pass"] is True
        assert E["R_squared"] >= 0.999

    def test_zero_porosity(self):
        """Test zero porosity gives E_0."""
        n = np.array([0.0])
        E = verify_c2_effective_modulus(n)
        assert E["max_error"] < 1e-6


class TestLatentHeat:
    """Test C3: Phase change latent heat."""

    def test_latent_heat_conservation(self):
        """Test latent heat energy conservation."""
        T = np.array([-10.0, -5.0, -1.0])
        S = np.array([5.0, 5.0, 5.0])
        Q = verify_c3_latent_heat(T, S)
        assert Q["pass"] is True


class TestPorosityEvolution:
    """Test C4: Porosity evolution."""

    def test_porosity_evolution(self):
        """Test porosity evolution rate."""
        grad_T = np.array([-0.1, 0.0, 0.1])
        dn_dt = np.array([1e-7, 0.0, -1e-7])
        result = verify_c4_porosity_evolution(grad_T, dn_dt)
        assert result["pass"] is True
        assert result["R_squared"] >= 0.90


class TestNegativeControl:
    """Test C5: Negative control."""

    def test_negative_control(self):
        """Test n=0 gives E=E_0."""
        result = verify_c5_negative_control()
        assert result["pass"] is True
        assert result["error"] < 1e-6


class TestGridConvergence:
    """Test C6: Grid convergence."""

    def test_grid_convergence(self):
        """Test grid convergence."""
        T = np.array([-10.0])
        S = np.array([5.0])
        result = verify_c6_grid_convergence(T, S)
        assert result["pass"] is True


class TestRunAllVerifications:
    """Test full verification run."""

    def test_run_all(self, tmp_path):
        """Test running all verifications."""
        results = run_all_verifications(output_dir=str(tmp_path))
        assert all(v["pass"] for v in results.values())
        assert os.path.exists(os.path.join(str(tmp_path), "results.json"))
        assert os.path.exists(os.path.join(str(tmp_path), "brine_volume_fraction.png"))
        assert os.path.exists(os.path.join(str(tmp_path), "effective_modulus.png"))
        assert os.path.exists(os.path.join(str(tmp_path), "porosity_evolution.png"))
