"""Regression test for benchmark DEM-BORN-HUANG-NONAFFINE (m31375, round 1).

The previous round (m31372) ended in no_progress because the benchmark case
was never created or run, even though the periodic k = 0 Born-Huang engine in
``src/tensordem/born_huang.py`` was already correct.  This test pins the
benchmark's acceptance criterion so a future regression of either the engine
or the case driver is caught:

1. the engine's diatomic-chain analysis must match the Born-Huang closed form
   within the registered gate (rel_tol 0.01 on the ratio; the kernel is in
   fact accurate to ~1e-16);
2. the engine must not be a silent no-op: the ratio is strictly below one for
   inequivalent springs and exactly one for equal springs;
3. the benchmark driver must exist and reproduce a PASS verdict end to end.

Test 3 fails on the pre-fix tree (the benchmark directory does not exist) and
passes after the case is in place.
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from tensordem import born_huang as bh  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "benchmarks" / "DEM-BORN-HUANG-NONAFFINE"
REL_TOL = 0.01  # registered gate (case.json); do not loosen


class DiatomicClosedFormGateTests(unittest.TestCase):
    """Acceptance criterion of the benchmark, applied to the engine directly."""

    def _analyze(self, k1: float, k2: float, L: float = 1.0) -> dict:
        network = bh.diatomic_chain_bonds(L, k1, k2, cells=3)
        return bh.bonded_lattice_analysis(network, modes=("xx",))["modes"]["xx"]

    def test_matches_closed_form_within_registered_gate(self) -> None:
        k1, k2, L = 2.0, 1.0, 1.0
        data = self._analyze(k1, k2, L)
        c11_relaxed = 2.0 * k1 * k2 / ((k1 + k2) * L)
        c11_affine = (k1 + k2) / (2.0 * L)
        ratio = 4.0 * k1 * k2 / (k1 + k2) ** 2
        self.assertLessEqual(
            abs(data["relaxed_constant_Pa"] - c11_relaxed) / c11_relaxed, REL_TOL)
        self.assertLessEqual(
            abs(data["affine_constant_Pa"] - c11_affine) / c11_affine, REL_TOL)
        self.assertLessEqual(
            abs(data["ratio_relaxed_to_affine"] - ratio) / ratio, REL_TOL)

    def test_engine_is_not_a_silent_no_op(self) -> None:
        """Inequivalent springs relax strictly; equal springs do not."""
        data = self._analyze(2.0, 1.0)
        self.assertLess(data["ratio_relaxed_to_affine"], 1.0)
        self.assertGreater(data["internal_strain_max_m"], 1e-3)
        equal = self._analyze(1.0, 1.0)
        self.assertLess(abs(equal["ratio_relaxed_to_affine"] - 1.0), 1e-12)
        self.assertLess(equal["internal_strain_max_m"], 1e-15)

    def test_ratio_is_invariant_to_cell_count(self) -> None:
        ratios = [
            bh.bonded_lattice_analysis(
                bh.diatomic_chain_bonds(1.0, 2.0, 1.0, cells=n), modes=("xx",))
            ["modes"]["xx"]["ratio_relaxed_to_affine"]
            for n in (3, 4, 5)
        ]
        self.assertLess(np.max(np.abs(np.array(ratios) - ratios[0])), 1e-12)


class BenchmarkDriverTests(unittest.TestCase):
    """End-to-end: the case driver must exist and reproduce a PASS verdict."""

    def test_driver_reproduces_pass_verdict(self) -> None:
        run_py = BENCH_DIR / "run.py"
        self.assertTrue(run_py.is_file(),
                        "benchmark case missing: benchmarks/DEM-BORN-HUANG-NONAFFINE/run.py")
        case = json.loads((BENCH_DIR / "case.json").read_text())
        self.assertEqual(case["code"], "DEM-BORN-HUANG-NONAFFINE")
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "results.json"
            proc = subprocess.run(
                [sys.executable, str(run_py), "--out", str(out)],
                cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=600,
                env={"PYTHONPATH": str(REPO_ROOT / "src"), "PATH": "/usr/bin:/bin"},
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            results = json.loads(out.read_text())
            self.assertEqual(results["verdict"], "PASS")
            for check in results["checks"].values():
                self.assertTrue(check["pass"], check)
            self.assertLess(results["route_cross_check"]["max_route_disagreement_rel"], 1e-12)


if __name__ == "__main__":
    unittest.main()
