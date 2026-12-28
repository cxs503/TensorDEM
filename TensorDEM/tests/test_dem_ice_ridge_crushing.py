"""
Unit test for DEM-ICE-RIDGE-CRUSHING benchmark.
Verifies that the crushing force matches Timco 2008 prediction within tolerance.
"""
import os
import sys
import unittest

# Add TensorDEM root to path
_HERE = os.path.dirname(os.path.abspath(__file__))
_DEM_ROOT = os.path.join(_HERE, "..", "..")
if _DEM_ROOT not in sys.path:
    sys.path.insert(0, _DEM_ROOT)

# Import benchmark functions
sys.path.insert(0, os.path.join(_DEM_ROOT, "TensorDEM", "benchmarks", "DEM_ICE_RIDGE_CRUSHING"))
from run import simulate_crushing, ICE_COMPRESSIVE_STRENGTH_PA, INDENTER_DIAMETER_M, REL_TOL


class TestIceRidgeCrushing(unittest.TestCase):
    def test_peak_force_ratio(self):
        """Verify F_peak / (sigma_c * A_projected) is within tolerance."""
        disp_hist, force_hist = simulate_crushing()
        F_peak = max(force_hist)
        delta_peak = disp_hist[force_hist.index(F_peak)]
        A_projected = INDENTER_DIAMETER_M * delta_peak
        F_analytical = ICE_COMPRESSIVE_STRENGTH_PA * A_projected
        ratio = F_peak / F_analytical if F_analytical > 0 else 1.0
        rel_error = abs(ratio - 1.0)
        self.assertLessEqual(rel_error, REL_TOL,
                             f"Rel error {rel_error:.4f} exceeds tolerance {REL_TOL}")


if __name__ == "__main__":
    unittest.main()
