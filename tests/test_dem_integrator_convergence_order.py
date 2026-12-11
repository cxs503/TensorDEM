"""Regression tests for the DEM integrator convergence-order benchmark.

Round 1 of the case DEM-INTEGRATOR-CONVERGENCE-ORDER (mission m31532)
measured the global position error of the shipped semi-implicit (symplectic)
Euler integrator at T = 5 *whole* periods of the oscillator.  That end time
is commensurate with the period, and there symplectic Euler is superconvergent:
both the O(dt) and the O(dt^2) terms of the position error carry the factor
sin(omega*T) = 0, so the error drops to O(dt^3) and the ladder measured
p = 3.15 instead of the true first order p = 1.  The integrator was correct;
the measurement point was degenerate.

These tests lock the corrected behaviour so that neither failure can come
back silently:

  * the shipped engine is first order when the error is measured at a
    non-commensurate end time (the gate the case now uses);
  * the commensurate end time keeps its superconvergence signature;
  * the max-norm ladder at the same (commensurate) horizon is first order,
    i.e. the horizon is not the problem -- the final-position metric is;
  * the engine time step is bit-for-bit the documented symplectic-Euler scheme;
  * the order test discriminates: a second-order control is rejected by the
    first-order gate;
  * the benchmark case itself runs end-to-end and reports PASS, with the
    registered reference value (1.0) and tolerance (rel_tol = 0.15) intact.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tensordem.integrator_order import (  # noqa: E402
    DT_LADDER_N,
    engine_matches_reference_scheme,
    measure_engine_order,
    measure_reference_order,
)

CASE_DIR = ROOT / "benchmarks" / "DEM-INTEGRATOR-CONVERGENCE-ORDER"
FINAL_TIME_S = 0.25
COMMENSURATE_FINAL_TIME_S = 5.0 * 2.0 * 3.141592653589793 / 10.0
P_MIN, P_MAX = 0.85, 1.15


class IntegratorOrderTests(unittest.TestCase):
    def test_shipped_engine_is_first_order_at_non_commensurate_end_time(self):
        """The gated quantity: order p of the shipped engine on the oscillator."""
        for engine_kind in ("3d", "2d"):
            with self.subTest(engine=engine_kind):
                meas = measure_engine_order(engine_kind, FINAL_TIME_S,
                                            n_ladder=DT_LADDER_N)
                self.assertTrue(P_MIN <= meas.convergence_order_p <= P_MAX,
                                f"{engine_kind}: p = {meas.convergence_order_p}")
                self.assertTrue(meas.monotone_decreasing)
                self.assertLess(meas.finest_error_m, 1.0e-3)

    def test_commensurate_end_time_keeps_its_superconvergence_signature(self):
        """T = 5 whole periods: sin(omega*T) = 0 -> error O(dt^3), p > 2."""
        meas = measure_engine_order("3d", COMMENSURATE_FINAL_TIME_S,
                                    n_ladder=DT_LADDER_N)
        self.assertGreater(meas.convergence_order_p, 2.5)
        self.assertLess(meas.convergence_order_p, 3.5)

    def test_max_norm_ladder_at_commensurate_horizon_is_first_order(self):
        """Same horizon, different metric: the max norm exposes the order."""
        meas = measure_engine_order("3d", COMMENSURATE_FINAL_TIME_S,
                                    n_ladder=DT_LADDER_N, metric="max_norm")
        self.assertLess(meas.convergence_order_p, 2.0)
        self.assertGreater(meas.convergence_order_p, 0.5)

    def test_engine_step_is_the_documented_symplectic_euler_scheme(self):
        """The engine must reproduce the explicit symplectic-Euler sequence."""
        check = engine_matches_reference_scheme(
            "3d", FINAL_TIME_S / DT_LADDER_N[-1], DT_LADDER_N[-1])
        self.assertLess(check["abs_difference_m"], 1e-15)
        self.assertLess(check["relative_difference"], 1e-14)

    def test_order_test_rejects_a_second_order_method(self):
        """A second-order control must fail the first-order gate."""
        control = measure_reference_order("velocity_verlet", FINAL_TIME_S,
                                          n_ladder=DT_LADDER_N)
        self.assertGreater(control.convergence_order_p, P_MAX)

    def test_benchmark_case_reports_pass_with_untouched_reference(self):
        """End-to-end: the case artifact runs and passes its own gate."""
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "results.json"
            env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
            proc = subprocess.run(
                [sys.executable, str(CASE_DIR / "run.py"), "--out", str(out)],
                cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=600)
            self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
            results = json.loads(out.read_text())
        self.assertEqual(results["verdict"], "PASS")
        self.assertTrue(results["gates"]["p_in_range_3d"])
        self.assertTrue(results["gates"]["p_in_range_2d_cross_check"])
        self.assertTrue(results["gates"]["monotone_decreasing"])
        self.assertTrue(results["gates"]["finest_error_below_1e-3_m"])
        self.assertTrue(results["gates"]["order_test_discriminates_2nd_order_control"])
        self.assertTrue(results["gates"]["engine_step_equals_symplectic_euler_scheme"])
        self.assertEqual(results["ref"]["value"], 1.0)
        self.assertEqual(results["tolerance"]["rel_tol"], 0.15)
        self.assertLessEqual(results["rel_error"]["convergence_order_p"], 0.15)

    def test_registered_case_file_keeps_reference_value_and_tolerance(self):
        """Guard against a silent relaxation of the acceptance thresholds."""
        case = json.loads((CASE_DIR / "case.json").read_text())
        self.assertEqual(case["ref"][0]["value"], 1.0)
        self.assertEqual(case["tolerance"]["rel_tol"], 0.15)
        self.assertIn("[0.85, 1.15]", case["tolerance"]["primary_gate"])
        self.assertIn("1e-3 m", case["tolerance"]["secondary_gate"])


if __name__ == "__main__":
    unittest.main()
