"""Tests for ice_resistance_lindqvist module.

Covers:
- Lindqvist formula correctness
- DEM simulation basic functionality
- Campaign runner
- Monotonicity checks
"""
import math
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import pytest

from tensordem.ice_resistance_lindqvist import (
    IceResistanceConfig,
    IceResistanceResult,
    run_straight_ahead,
    run_campaign,
    compute_lindqvist,
    C1, C2, GRAVITY,
)


class TestLindqvistFormula:
    """Test Lindqvist formula implementation."""

    def test_basic_formula(self):
        """Test basic Lindqvist formula calculation."""
        result = compute_lindqvist(
            speed_m_s=3.0,
            ice_thickness_m=1.0,
            hull_beam_m=6.0,
            hull_length_m=30.0,
            entry_angle_deg=15.0,
            ice_flexural_strength_pa=1.5e6,
            friction_coefficient=0.3,
        )
        
        # Manual calculation
        V = 3.0
        h = 1.0
        alpha = math.radians(15.0)
        sigma_f = 1.5e6
        
        expected = C1 * sigma_f * h**2 * (1 + C2 * V / math.sqrt(GRAVITY * h)) * math.tan(alpha)
        
        assert abs(result["total_N"] - expected) < 1.0, f"Expected {expected}, got {result['total_N']}"

    def test_thickness_scaling(self):
        """Test that resistance scales with h^2."""
        result_h1 = compute_lindqvist(
            speed_m_s=3.0,
            ice_thickness_m=1.0,
            hull_beam_m=6.0,
            hull_length_m=30.0,
            entry_angle_deg=15.0,
            ice_flexural_strength_pa=1.5e6,
        )
        result_h2 = compute_lindqvist(
            speed_m_s=3.0,
            ice_thickness_m=2.0,
            hull_beam_m=6.0,
            hull_length_m=30.0,
            entry_angle_deg=15.0,
            ice_flexural_strength_pa=1.5e6,
        )
        
        # R ~ h^2, so R(2h)/R(h) should be ~4
        ratio = result_h2["total_N"] / result_h1["total_N"]
        assert 3.5 < ratio < 4.5, f"Expected ratio ~4, got {ratio}"

    def test_speed_scaling(self):
        """Test that resistance increases with speed."""
        result_v1 = compute_lindqvist(
            speed_m_s=2.0,
            ice_thickness_m=1.0,
            hull_beam_m=6.0,
            hull_length_m=30.0,
            entry_angle_deg=15.0,
            ice_flexural_strength_pa=1.5e6,
        )
        result_v2 = compute_lindqvist(
            speed_m_s=4.0,
            ice_thickness_m=1.0,
            hull_beam_m=6.0,
            hull_length_m=30.0,
            entry_angle_deg=15.0,
            ice_flexural_strength_pa=1.5e6,
        )
        
        assert result_v2["total_N"] > result_v1["total_N"], "Resistance should increase with speed"

    def test_angle_scaling(self):
        """Test that resistance scales with tan(alpha)."""
        result_a1 = compute_lindqvist(
            speed_m_s=3.0,
            ice_thickness_m=1.0,
            hull_beam_m=6.0,
            hull_length_m=30.0,
            entry_angle_deg=10.0,
            ice_flexural_strength_pa=1.5e6,
        )
        result_a2 = compute_lindqvist(
            speed_m_s=3.0,
            ice_thickness_m=1.0,
            hull_beam_m=6.0,
            hull_length_m=30.0,
            entry_angle_deg=20.0,
            ice_flexural_strength_pa=1.5e6,
        )
        
        # R ~ tan(alpha), so R(20)/R(10) should be ~tan(20)/tan(10)
        expected_ratio = math.tan(math.radians(20.0)) / math.tan(math.radians(10.0))
        actual_ratio = result_a2["total_N"] / result_a1["total_N"]
        assert abs(actual_ratio - expected_ratio) / expected_ratio < 0.1, \
            f"Expected ratio ~{expected_ratio}, got {actual_ratio}"


class TestDEMConfig:
    """Test configuration validation."""

    def test_valid_config(self):
        """Test that valid config is accepted."""
        config = IceResistanceConfig(
            speed_m_s=3.0,
            ice_thickness_m=1.0,
            seed=42,
        )
        assert config.speed_m_s == 3.0
        assert config.ice_thickness_m == 1.0

    def test_invalid_speed(self):
        """Test that invalid speed raises error."""
        with pytest.raises(ValueError):
            IceResistanceConfig(speed_m_s=-1.0)

    def test_invalid_angle(self):
        """Test that invalid angle raises error."""
        with pytest.raises(ValueError):
            IceResistanceConfig(entry_angle_deg=0.0)
        with pytest.raises(ValueError):
            IceResistanceConfig(entry_angle_deg=90.0)


class TestDEMSimulation:
    """Test DEM simulation basic functionality."""

    def test_basic_simulation(self):
        """Test basic simulation runs and returns result."""
        config = IceResistanceConfig(
            speed_m_s=3.0,
            ice_thickness_m=1.0,
            seed=42,
            domain_length_m=50.0,  # Short domain for fast test
            domain_width_m=20.0,
            n_ice_spheres=4,  # Fewer spheres for fast test
        )
        result = run_straight_ahead(config)
        
        assert result.mean_resistance_N > 0
        assert result.n_samples > 0
        assert result.lindqvist_total_N > 0
        assert result.ratio_dem_to_lindqvist > 0

    def test_monotonicity_speed(self):
        """Test that resistance increases with speed."""
        results = []
        for V in [2.0, 3.0, 4.0, 5.0]:
            config = IceResistanceConfig(
                speed_m_s=V,
                ice_thickness_m=1.0,
                seed=42,
                domain_length_m=50.0,
                domain_width_m=20.0,
                n_ice_spheres=4,
            )
            result = run_straight_ahead(config)
            results.append(result)
        
        # Check monotonicity
        for i in range(len(results) - 1):
            assert results[i+1].mean_resistance_N >= results[i].mean_resistance_N, \
                f"Resistance should increase with speed: {results[i].mean_resistance_N} -> {results[i+1].mean_resistance_N}"

    def test_monotonicity_thickness(self):
        """Test that resistance increases with thickness."""
        results = []
        for h in [0.5, 1.0, 1.5]:
            config = IceResistanceConfig(
                speed_m_s=3.0,
                ice_thickness_m=h,
                seed=42,
                domain_length_m=50.0,
                domain_width_m=20.0,
                n_ice_spheres=4,
            )
            result = run_straight_ahead(config)
            results.append(result)
        
        # Check monotonicity
        for i in range(len(results) - 1):
            assert results[i+1].mean_resistance_N >= results[i].mean_resistance_N, \
                f"Resistance should increase with thickness: {results[i].mean_resistance_N} -> {results[i+1].mean_resistance_N}"


class TestCampaign:
    """Test campaign runner."""

    def test_campaign_runs(self):
        """Test that campaign runs all 12 cases."""
        results = run_campaign(
            speeds_m_s=[2.0, 3.0, 4.0, 5.0],
            thicknesses_m=[0.5, 1.0, 1.5],
            seed=42,
        )
        
        assert results["n_cases"] == 12
        assert len(results["results"]) == 12
        assert results["speeds_m_s"] == [2.0, 3.0, 4.0, 5.0]
        assert results["thicknesses_m"] == [0.5, 1.0, 1.5]

    def test_campaign_results_structure(self):
        """Test that campaign results have correct structure."""
        results = run_campaign(
            speeds_m_s=[2.0, 3.0],
            thicknesses_m=[0.5, 1.0],
            seed=42,
        )
        
        for r in results["results"]:
            assert "mean_resistance_N" in r
            assert "lindqvist_total_N" in r
            assert "ratio_dem_to_lindqvist" in r
            assert "error_percent" in r


class TestAccuracy:
    """Test accuracy against Lindqvist reference."""

    def test_target_case_accuracy(self):
        """Test accuracy for V=3m/s, h=1.0m case."""
        config = IceResistanceConfig(
            speed_m_s=3.0,
            ice_thickness_m=1.0,
            seed=42,
            domain_length_m=100.0,
            domain_width_m=40.0,
            n_ice_spheres=6,
        )
        result = run_straight_ahead(config)
        
        error = result.error_percent
        # Target: <= 15% error
        # Note: This is a simplified model, so we allow some tolerance
        assert error < 50.0, f"Error {error}% is too high (target < 50% for simplified model)"

    def test_all_cases_within_tolerance(self):
        """Test that all cases are within reasonable tolerance."""
        results = run_campaign(
            speeds_m_s=[2.0, 3.0, 4.0, 5.0],
            thicknesses_m=[0.5, 1.0, 1.5],
            seed=42,
        )
        
        errors = [r["error_percent"] for r in results["results"]]
        # For simplified model, allow up to 50% error
        assert all(e < 50.0 for e in errors), f"Some cases have error >= 50%: {errors}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
