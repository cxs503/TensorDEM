"""Regression test: 2-D square-lattice Born-Huang (k = 0) non-affine validation.

Pins the acceptance criterion of benchmark DEM-BORN-HUANG-NONAFFINE-2D
(m31844): the periodic k = 0 Born-Huang engine, extended to the 2-D square
lattice (one atom per primitive cell, 8-neighbour central-force network),
must report

1. c11/c12/c66 matching the Cauchy-Born closed form
   ``C11 = C22 = k_a + k_d``, ``C12 = C66 = k_d`` to machine precision;
2. a vanishing non-affine correction (ratio_relaxed_to_affine = 1 to 1e-12)
   -- the one-atom-basis Bravais lattice is force-balanced in the affine
   state, so ``Xi = 0`` identically;
3. supercell-size invariance (the answer is a bulk property, not a
   finite-cell artifact);
4. a finite-difference convergence order >= 1.8 (central second differences
   of the exact affine strain energy are second-order accurate).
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
BENCH_DIR = REPO_ROOT / "benchmarks" / "dem-born-huang-nonaffine"
K_A, K_D = 2.0, 1.0
REL_TOL = 0.02
CONV_ORDER_MIN = 1.8


class SquareLatticeClosedFormTests(unittest.TestCase):
    """The 2-D engine must reproduce the Cauchy-Born closed form."""

    def _constants(self, k_a: float = K_A, k_d: float = K_D) -> dict:
        net = bh.square_lattice_bonds(1.0, (3, 3), k_a, k_d)
        res = bh.bonded_lattice_analysis(net, dim=2)
        m = res["modes"]
        c11 = m["xx"]["relaxed_constant_Pa"]
        c12 = (m["biaxial"]["relaxed_constant_Pa"] - 2 * c11) / 2
        c66 = m["shear"]["relaxed_constant_Pa"]
        return {"c11": c11, "c12": c12, "c66": c66}

    def test_c11_matches_closed_form(self) -> None:
        got = self._constants()["c11"]
        self.assertLess(abs(got - (K_A + K_D)) / (K_A + K_D), 1e-12)

    def test_c12_matches_closed_form(self) -> None:
        got = self._constants()["c12"]
        self.assertLess(abs(got - K_D) / K_D, 1e-12)

    def test_c66_matches_closed_form(self) -> None:
        got = self._constants()["c66"]
        self.assertLess(abs(got - K_D) / K_D, 1e-12)

    def test_non_affine_correction_vanishes(self) -> None:
        """One-atom-basis Bravais lattice: f = 0, so relaxed == affine."""
        net = bh.square_lattice_bonds(1.0, (3, 3), K_A, K_D)
        res = bh.bonded_lattice_analysis(net, dim=2)
        for mode, data in res["modes"].items():
            self.assertLess(abs(data["ratio_relaxed_to_affine"] - 1.0), 1e-12, mode)
            self.assertLess(data["internal_strain_max_m"], 1e-15, mode)

    def test_supercell_size_invariance(self) -> None:
        """The answer is a bulk property, not a finite-cell artifact."""
        c11s = []
        for sc in ((3, 3), (4, 4), (5, 5), (6, 6)):
            net = bh.square_lattice_bonds(1.0, sc, K_A, K_D)
            res = bh.bonded_lattice_analysis(net, dim=2)
            c11s.append(res["modes"]["xx"]["relaxed_constant_Pa"])
        self.assertLess(max(c11s) - min(c11s), 1e-12)


class FiniteDifferenceConvergenceTests(unittest.TestCase):
    """Central second differences of the exact affine energy are O(h^2)."""

    def _exact_energy(self, net: dict, eps: np.ndarray) -> float:
        vec = np.asarray(net["vectors"], dtype=float)
        stiff = np.asarray(net["stiffness"], dtype=float)
        vol = abs(float(np.linalg.det(net["cell"]))) * int(net["cells"])
        delta = vec + vec @ eps.T
        ext = np.linalg.norm(delta, axis=1) - np.linalg.norm(vec, axis=1)
        return float(0.5 * (stiff * ext**2).sum() / vol)

    def test_convergence_order_at_least_1_8(self) -> None:
        net = bh.square_lattice_bonds(1.0, (3, 3), K_A, K_D)
        res = bh.bonded_lattice_analysis(net, dim=2)
        c11_exact = res["modes"]["xx"]["relaxed_constant_Pa"]
        E11 = np.array([[1.0, 0.0], [0.0, 0.0]])
        hs = [1e-2, 1e-3, 1e-4, 1e-5]
        errors = []
        for h in hs:
            zero = self._exact_energy(net, np.zeros((2, 2)))
            c = (self._exact_energy(net, E11 * h) - 2 * zero
                 + self._exact_energy(net, -E11 * h)) / (h * h)
            errors.append(abs(c - c11_exact))
        order = float(np.polyfit(np.log(hs), np.log(errors), 1)[0])
        self.assertGreaterEqual(order, CONV_ORDER_MIN)


class BenchmarkDriverTests(unittest.TestCase):
    """End-to-end: the case driver must exist and reproduce a PASS verdict."""

    def test_driver_reproduces_pass_verdict(self) -> None:
        run_py = BENCH_DIR / "run.py"
        self.assertTrue(run_py.is_file(),
                        "benchmark case missing: benchmarks/dem-born-huang-nonaffine/run.py")
        case = json.loads((BENCH_DIR / "case.json").read_text())
        self.assertEqual(case["code"], "DEM-BORN-HUANG-NONAFFINE-2D")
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
            self.assertLess(results["route_cross_check"]["max_route_disagreement_rel"], 1e-10)


if __name__ == "__main__":
    unittest.main()
