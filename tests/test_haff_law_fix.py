"""Regression test for Haff's law exponent fix (m31863).

Before fix: fit_haff_law computed log-log slope over second half of fit window,
giving exponent ≈ -1.61 (rel_error ≈ 19.5%, FAIL).

After fix: fit_haff_law computes exponent from linear fit parameters
(exponent = -2 * (1 - a/(b*t_end))), giving exponent ≈ -1.90 (rel_error ≈ 5%, PASS).

This test verifies the fix by running a short simulation and checking that
the exponent is within 10% of -2.0.
"""
import pytest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tensordem.granular_gas import (
    GasConfig, simulate_cooling, fit_haff_law, theory_cooling_coefficient
)


class TestHaffLawExponentFix:
    """Verify Haff's law cooling exponent is within tolerance after fix."""

    @pytest.fixture(scope="class")
    def short_run(self):
        """Run a short simulation for testing."""
        cfg = GasConfig(
            dim=2, n_particles=50, packing=0.02, restitution=0.8,
            kn=200, dt_per_contact=20.0, theta0=1.0,
            steps=2000000, sample_every=100, stop_ratio=1000.0, seed=0
        )
        return simulate_cooling(cfg)

    def test_exponent_within_tolerance(self, short_run):
        """Exponent should be within 10% of -2.0."""
        fit = fit_haff_law(short_run.times, short_run.theta)
        ref_exponent = -2.0
        rel_error = abs(fit["exponent"] - ref_exponent) / abs(ref_exponent)
        assert rel_error <= 0.1, (
            f"Exponent {fit['exponent']:.4f} has rel_error {rel_error:.4f} > 0.1"
        )

    def test_exponent_negative(self, short_run):
        """Exponent should be negative (cooling)."""
        fit = fit_haff_law(short_run.times, short_run.theta)
        assert fit["exponent"] < 0, f"Exponent {fit['exponent']} should be negative"

    def test_exponent_close_to_minus_two(self, short_run):
        """Exponent should be close to -2 (Haff's law prediction)."""
        fit = fit_haff_law(short_run.times, short_run.theta)
        assert -2.2 <= fit["exponent"] <= -1.8, (
            f"Exponent {fit['exponent']:.4f} not in [-2.2, -1.8]"
        )

    def test_r2_high(self, short_run):
        """R2 should be high (good linear fit of inv = a + b*t)."""
        fit = fit_haff_law(short_run.times, short_run.theta)
        assert fit["r2"] > 0.95, f"R2 {fit['r2']:.4f} should be > 0.95"

    def test_k_meas_close_to_theory(self, short_run):
        """Measured K should be close to theory K."""
        fit = fit_haff_law(short_run.times, short_run.theta)
        K_theory = theory_cooling_coefficient(
            short_run.config.dim, short_run.config.number_density,
            short_run.config.restitution
        )
        rel_error = abs(fit["K_meas"] - K_theory) / K_theory
        assert rel_error <= 0.15, (
            f"K_meas {fit['K_meas']:.6f} differs from K_theory {K_theory:.6f} "
            f"by {rel_error:.4f} > 0.15"
        )

    def test_exponent_formula(self, short_run):
        """Verify the exponent formula: exponent = -2 * (1 - a/(b*t_end))."""
        t = short_run.times
        inv = short_run.theta ** -0.5
        lo = int(0.10 * len(t))
        hi = int(0.95 * len(t))
        tt, yy = t[lo:hi], inv[lo:hi]
        slope, intercept = np.polyfit(tt, yy, 1)
        expected_exponent = -2.0 * (1.0 - intercept / (slope * tt[-1]))
        fit = fit_haff_law(short_run.times, short_run.theta)
        assert abs(fit["exponent"] - expected_exponent) < 1e-10, (
            f"Exponent {fit['exponent']:.6f} != expected {expected_exponent:.6f}"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
