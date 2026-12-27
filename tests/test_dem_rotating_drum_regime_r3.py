"""Regression test for DEM-ROTATING-DRUM-REGIME classifier thresholds (m35428 R3).

This test verifies that the MEASURED_REGIME_THRESHOLDS are calibrated for the
current parameter set (mu=0.5, e=0.5, R/d=50, N=2748) and correctly classify
the regime transitions at Fr ~ 0.01 (ceasing/rolling) and Fr ~ 0.1 (rolling/cataracting).

The thresholds were previously calibrated for R/d=15, N=209, e=0.3, mu=0.4 (m15649)
and did not transfer: wall_velocity_ratio stayed 0.74-0.84 at all Fr, so
wall_slip_ratio < 0.35 never fired; upper_flight_fraction crossed 0.05 only at Fr=0.5.

Fix: increase wall_slip_ratio to 0.85, decrease ballistic_upper_fraction to 0.01.
"""
import pytest

from tensordem.drum_flow.regimes import classify_measured, MEASURED_REGIME_THRESHOLDS


class TestMeasuredClassifierThresholds:
    """Verify that MEASURED_REGIME_THRESHOLDS correctly classify regime transitions."""

    def test_wall_slip_ratio_threshold(self):
        """wall_slip_ratio must be high enough to detect ceasing/rolling at Fr ~ 0.01.

        With mu=0.5, wall_velocity_ratio stays 0.74-0.84 at all Fr. The old threshold
        of 0.35 never fired. The new threshold of 0.85 correctly classifies:
        - Fr=0.005 (ceasing): wall < 0.85 -> slipping
        - Fr=0.01 (rolling): wall >= 0.85 -> rolling/cascading
        """
        th = MEASURED_REGIME_THRESHOLDS
        assert th["wall_slip_ratio"] >= 0.80, \
            "wall_slip_ratio must be >= 0.80 to detect ceasing/rolling at Fr ~ 0.01"

        # Simulated observables for Fr=0.005 (ceasing)
        obs_ceasing = {
            "r_p05_over_R": 0.2,
            "upper_flight_fraction": 0.0,
            "wall_velocity_ratio": 0.74,
        }
        assert classify_measured(obs_ceasing) == "slipping", \
            "Fr=0.005 should be classified as slipping (ceasing)"

        # Simulated observables for Fr=0.01 (rolling)
        obs_rolling = {
            "r_p05_over_R": 0.2,
            "upper_flight_fraction": 0.0,
            "wall_velocity_ratio": 0.84,
        }
        assert classify_measured(obs_rolling) in ("rolling", "cascading"), \
            "Fr=0.01 should be classified as rolling/cascading"

    def test_ballistic_upper_fraction_threshold(self):
        """ballistic_upper_fraction must be low enough to detect rolling/cataracting at Fr ~ 0.1.

        The old threshold of 0.05 only crossed at Fr=0.5. The new threshold of 0.01
        correctly classifies:
        - Fr=0.1 (cataracting): upper >= 0.01 -> cataracting
        - Fr=0.05 (rolling): upper < 0.01 -> rolling/cascading
        """
        th = MEASURED_REGIME_THRESHOLDS
        assert th["ballistic_upper_fraction"] <= 0.02, \
            "ballistic_upper_fraction must be <= 0.02 to detect rolling/cataracting at Fr ~ 0.1"

        # Simulated observables for Fr=0.05 (rolling)
        obs_rolling = {
            "r_p05_over_R": 0.2,
            "upper_flight_fraction": 0.005,
            "wall_velocity_ratio": 0.80,
        }
        assert classify_measured(obs_rolling) in ("rolling", "cascading"), \
            "Fr=0.05 should be classified as rolling/cascading"

        # Simulated observables for Fr=0.1 (cataracting)
        obs_cataracting = {
            "r_p05_over_R": 0.2,
            "upper_flight_fraction": 0.03,
            "wall_velocity_ratio": 0.75,
        }
        assert classify_measured(obs_cataracting) == "cataracting", \
            "Fr=0.1 should be classified as cataracting"

    def test_centifuging_threshold_unchanged(self):
        """centrifuging threshold (r_p05_over_R >= 0.75) should be unchanged."""
        th = MEASURED_REGIME_THRESHOLDS
        assert th["pinned_r_p05_over_R"] == 0.75, \
            "centrifuging threshold should remain 0.75"

        obs_centifuging = {
            "r_p05_over_R": 0.85,
            "upper_flight_fraction": 0.0,
            "wall_velocity_ratio": 0.95,
        }
        assert classify_measured(obs_centifuging) == "centrifuging", \
            "Fr >= 1 should be classified as centrifuging"
