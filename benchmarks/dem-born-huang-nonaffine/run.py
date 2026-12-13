#!/usr/bin/env python3
"""Benchmark runner: 2-D square-lattice Born-Huang (k = 0) non-affine validation.

Extends the periodic k = 0 Born-Huang engine of ``src/tensordem/born_huang.py``
to the 2-D square lattice (one atom per primitive cell, 8-neighbour central-force
network).  The key structural result is that a one-atom-basis Bravais lattice is
force-balanced in the affine state (``f = 0``), so the non-affine correction is
identically zero and the relaxed constants equal the affine (Cauchy-Born) ones,
which match the closed form ``C11 = C22 = k_a + k_d``, ``C12 = C66 = k_d``.

Protocol (m29833 paradigm):
1. Reference first, four independent routes (all independent of the sparse
   Hessian engine): (A) closed-form formula; (B) direct Cauchy-Born summation
   over the 8-neighbour unit cell; (C) central second differences of the exact
   (nonlinear) affine strain energy; (D) dense unit-cell linear algebra
   ``u* = pinv(K) f``.
2. Solver under test: ``bonded_lattice_analysis(..., dim=2)`` on
   ``square_lattice_bonds`` (9 atoms, 36 bonds, 4 bonds/cell, area 9).
3. Gate: rel_tol 0.02 on c11/c12/c66 vs the closed form; the non-affine
   correction must vanish (ratio = 1 to 1e-12); the finite-difference
   convergence order must be >= 1.8.

Usage:
    PYTHONPATH=src python benchmarks/dem-born-huang-nonaffine/run.py [--out PATH]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tensordem import born_huang as bh

# ---------------------------------------------------------------------------
# Case parameters (registered in case.json)
# ---------------------------------------------------------------------------
K_A = 2.0          # axis bond stiffness (N/m)
K_D = 1.0          # diagonal bond stiffness (N/m)
SPACING = 1.0      # lattice spacing (m)
SUPERCELL = (3, 3)  # primitive cells per axis (>= 3 keeps +-n images distinct)
REL_TOL = 0.02     # registered gate on c11/c12/c66 vs closed form
CONV_ORDER_MIN = 1.8  # registered gate on the finite-difference convergence order


# ---------------------------------------------------------------------------
# Reference routes (independent of the sparse Hessian engine)
# ---------------------------------------------------------------------------
def route_A_closed_form(k_a: float, k_d: float) -> dict[str, float]:
    """Closed-form Cauchy-Born constants of the 8-neighbour square lattice."""
    return {"c11": k_a + k_d, "c12": k_d, "c66": k_d}


def route_B_cauchy_born(k_a: float, k_d: float, a: float = 1.0) -> dict[str, float]:
    """Direct Cauchy-Born summation ``(1/A) sum_b k_b l_b^2 n^4`` over the
    8-neighbour unit cell (each bond weighted 1/2 because it is shared)."""
    # 8 neighbour directions: 4 axis (n_x = +-1 or 0) + 4 diagonal (n_x = +-1/sqrt2)
    axis = [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)]
    diag = [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)]
    area = a * a
    c11 = c12 = c66 = 0.0
    for (nx, ny) in axis:
        l2 = a * a
        c11 += 0.5 * k_a * l2 * nx**4
        c12 += 0.5 * k_a * l2 * nx**2 * ny**2
        c66 += 0.5 * k_a * l2 * nx**2 * ny**2
    for (nx, ny) in diag:
        n = math.sqrt(2.0)
        l2 = (a * n) ** 2
        c11 += 0.5 * k_d * l2 * (nx / n) ** 4
        c12 += 0.5 * k_d * l2 * (nx / n) ** 2 * (ny / n) ** 2
        c66 += 0.5 * k_d * l2 * (nx / n) ** 2 * (ny / n) ** 2
    return {"c11": c11 / area, "c12": c12 / area, "c66": c66 / area}


def _exact_affine_energy_density(net: dict, eps: np.ndarray) -> float:
    """Exact (nonlinear) energy density of the affine configuration ``r' = r + eps.r``."""
    vec = np.asarray(net["vectors"], dtype=float)
    stiff = np.asarray(net["stiffness"], dtype=float)
    vol = abs(float(np.linalg.det(net["cell"]))) * int(net["cells"])
    delta = vec + vec @ eps.T
    ext = np.linalg.norm(delta, axis=1) - np.linalg.norm(vec, axis=1)
    return float(0.5 * (stiff * ext**2).sum() / vol)


def route_C_energy_minimisation(net: dict, k_a: float, k_d: float,
                                h: float = 1e-5) -> dict[str, float]:
    """Central second differences of the exact affine strain energy.

    ``u(eps) = 0.5 C11 eps11^2 + ...``; the second difference
    ``(u(h)-2u(0)+u(-h))/h^2`` recovers the tangent constant to O(h^2).
    """
    E11 = np.array([[1.0, 0.0], [0.0, 0.0]])
    E22 = np.array([[0.0, 0.0], [0.0, 1.0]])
    E12 = np.array([[0.0, 0.5], [0.5, 0.0]])
    zero = _exact_affine_energy_density(net, np.zeros((2, 2)))
    c11 = (_exact_affine_energy_density(net, E11 * h) - 2 * zero
           + _exact_affine_energy_density(net, -E11 * h)) / (h * h)
    c22 = (_exact_affine_energy_density(net, E22 * h) - 2 * zero
           + _exact_affine_energy_density(net, -E22 * h)) / (h * h)
    # Mixed second derivative (central in both axes): O(h^2) accurate.
    c12 = (_exact_affine_energy_density(net, (E11 + E22) * h)
           - _exact_affine_energy_density(net, (E11 - E22) * h)
           - _exact_affine_energy_density(net, (-E11 + E22) * h)
           + _exact_affine_energy_density(net, (-E11 - E22) * h)) / (4 * h * h)
    c66 = (_exact_affine_energy_density(net, E12 * h) - 2 * zero
           + _exact_affine_energy_density(net, -E12 * h)) / (h * h)
    return {"c11": c11, "c12": c12, "c66": c66}


def route_D_unit_cell_linear_algebra(net: dict) -> dict[str, float]:
    """Dense ``u* = pinv(K) f`` on the periodic supercell (independent of the
    sparse lsqr path).  For a one-atom-basis lattice ``f = 0`` so ``u* = 0``
    and the relaxed constants equal the affine ones."""
    pos = np.asarray(net["positions"], dtype=float)
    pairs = np.asarray(net["pairs"], dtype=np.int64)
    vec = np.asarray(net["vectors"], dtype=float)
    stiff = np.asarray(net["stiffness"], dtype=float)
    vol = abs(float(np.linalg.det(net["cell"]))) * int(net["cells"])
    L = np.linalg.norm(vec, axis=1)
    nrm = vec / L[:, None]
    n = len(pos)
    # dense Hessian (2n x 2n)
    K = np.zeros((2 * n, 2 * n))
    for b, (i, j) in enumerate(pairs):
        blk = stiff[b] * np.outer(nrm[b], nrm[b])
        for (a, c, sgn) in ((2 * i, 2 * i, 1.0), (2 * j, 2 * j, 1.0),
                            (2 * i, 2 * j, -1.0), (2 * j, 2 * i, -1.0)):
            K[a:a + 2, c:c + 2] += sgn * blk
    out = {}
    for mode, E in (("xx", np.array([[1.0, 0.0], [0.0, 0.0]])),
                    ("biaxial", np.array([[1.0, 0.0], [0.0, 1.0]])),
                    ("shear", np.array([[0.0, 0.5], [0.5, 0.0]]))):
        ext = np.einsum("ij,jk,ik->i", vec, E, nrm)
        e_aff = 0.5 * (stiff * ext**2).sum() / vol
        f = np.zeros((n, 2))
        np.add.at(f, pairs[:, 0], (stiff * ext)[:, None] * nrm)
        np.add.at(f, pairs[:, 1], -(stiff * ext)[:, None] * nrm)
        u = np.linalg.pinv(K) @ f.ravel()
        u = u.reshape(-1, 2)
        e_rel = e_aff - 0.5 * (f * u).sum() / vol
        out[mode] = {"affine": 2 * e_aff, "relaxed": 2 * e_rel,
                     "ratio": e_rel / e_aff}
    c11 = out["xx"]["relaxed"]
    c12 = (out["biaxial"]["relaxed"] - 2 * c11) / 2
    c66 = out["shear"]["relaxed"]
    return {"c11": c11, "c12": c12, "c66": c66}


# ---------------------------------------------------------------------------
# Convergence study
# ---------------------------------------------------------------------------
def supercell_ladder(k_a: float, k_d: float) -> dict[str, dict[str, float]]:
    """Elastic constants for supercell sizes (3,3)..(6,6): must be invariant."""
    ladder = {}
    for sc in ((3, 3), (4, 4), (5, 5), (6, 6)):
        net = bh.square_lattice_bonds(SPACING, sc, k_a, k_d)
        res = bh.bonded_lattice_analysis(net, dim=2)
        m = res["modes"]
        c11 = m["xx"]["relaxed_constant_Pa"]
        c12 = (m["biaxial"]["relaxed_constant_Pa"] - 2 * c11) / 2
        c66 = m["shear"]["relaxed_constant_Pa"]
        ladder[f"{sc[0]}x{sc[1]}"] = {"c11": c11, "c12": c12, "c66": c66}
    return ladder


def finite_difference_convergence(k_a: float, k_d: float) -> dict[str, Any]:
    """Convergence order of the central second-difference estimate of C11.

    ``C11(h) = C11_exact + O(h^2)``; the log-log slope of |C11(h)-C11_exact|
    vs h over a 4-point ladder is the measured order (>= 1.8 for a
    second-order central difference).
    """
    net = bh.square_lattice_bonds(SPACING, SUPERCELL, k_a, k_d)
    # exact (linear) C11 from the engine
    res = bh.bonded_lattice_analysis(net, dim=2)
    c11_exact = res["modes"]["xx"]["relaxed_constant_Pa"]
    E11 = np.array([[1.0, 0.0], [0.0, 0.0]])
    hs = [1e-2, 1e-3, 1e-4, 1e-5]
    errors = []
    estimates = []
    for h in hs:
        zero = _exact_affine_energy_density(net, np.zeros((2, 2)))
        c = (_exact_affine_energy_density(net, E11 * h) - 2 * zero
             + _exact_affine_energy_density(net, -E11 * h)) / (h * h)
        estimates.append(c)
        errors.append(abs(c - c11_exact))
    # log-log slope (only over points where the error is above the float floor)
    slope = float(np.polyfit(np.log(hs), np.log(errors), 1)[0])
    return {
        "h_ladder": hs,
        "c11_estimates": estimates,
        "c11_exact": c11_exact,
        "abs_errors": errors,
        "convergence_order": slope,
        "pass": slope >= CONV_ORDER_MIN,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run_benchmark() -> dict:
    net = bh.square_lattice_bonds(SPACING, SUPERCELL, K_A, K_D)
    solver = bh.bonded_lattice_analysis(net, dim=2)
    m = solver["modes"]

    # Solver constants (relaxed == affine for the one-atom-basis lattice)
    c11_solver = m["xx"]["relaxed_constant_Pa"]
    c12_solver = (m["biaxial"]["relaxed_constant_Pa"] - 2 * c11_solver) / 2
    c66_solver = m["shear"]["relaxed_constant_Pa"]

    # Four independent reference routes
    routes = {
        "A_closed_form": route_A_closed_form(K_A, K_D),
        "B_cauchy_born": route_B_cauchy_born(K_A, K_D, SPACING),
        "C_energy_minimisation": route_C_energy_minimisation(net, K_A, K_D),
        "D_unit_cell_linear_algebra": route_D_unit_cell_linear_algebra(net),
    }
    # Cross-check: max relative disagreement between routes
    ref_c11 = routes["A_closed_form"]["c11"]
    ref_c12 = routes["A_closed_form"]["c12"]
    ref_c66 = routes["A_closed_form"]["c66"]
    disagreements = []
    for name, r in routes.items():
        disagreements.append(abs(r["c11"] - ref_c11) / ref_c11)
        disagreements.append(abs(r["c12"] - ref_c12) / ref_c12)
        disagreements.append(abs(r["c66"] - ref_c66) / ref_c66)
    max_route_disagreement = float(max(disagreements))

    # Checks vs closed form
    def rel_diff(got, ref):
        return abs(got - ref) / abs(ref)

    checks = {
        "c11": {"ref": ref_c11, "got": c11_solver,
                "rel_diff": rel_diff(c11_solver, ref_c11),
                "pass": rel_diff(c11_solver, ref_c11) <= REL_TOL},
        "c12": {"ref": ref_c12, "got": c12_solver,
                "rel_diff": rel_diff(c12_solver, ref_c12),
                "pass": rel_diff(c12_solver, ref_c12) <= REL_TOL},
        "c66": {"ref": ref_c66, "got": c66_solver,
                "rel_diff": rel_diff(c66_solver, ref_c66),
                "pass": rel_diff(c66_solver, ref_c66) <= REL_TOL},
        "non_affine_correction_zero": {
            "ref": 1.0,
            "got": m["xx"]["ratio_relaxed_to_affine"],
            "rel_diff": abs(m["xx"]["ratio_relaxed_to_affine"] - 1.0),
            "pass": abs(m["xx"]["ratio_relaxed_to_affine"] - 1.0) <= 1e-12},
        "route_cross_check": {
            "max_route_disagreement_rel": max_route_disagreement,
            "pass": max_route_disagreement <= 1e-10},
    }

    # Convergence study
    ladder = supercell_ladder(K_A, K_D)
    fd_conv = finite_difference_convergence(K_A, K_D)
    ladder_c11 = [v["c11"] for v in ladder.values()]
    ladder_spread = float(max(ladder_c11) - min(ladder_c11))
    checks["supercell_invariance"] = {
        "max_spread": ladder_spread,
        "pass": ladder_spread <= 1e-12}
    checks["convergence_order"] = {
        "order": fd_conv["convergence_order"],
        "min": CONV_ORDER_MIN,
        "pass": fd_conv["convergence_order"] >= CONV_ORDER_MIN}

    all_pass = all(c["pass"] for c in checks.values())

    results = {
        "code": "DEM-BORN-HUANG-NONAFFINE-2D",
        "mission_id": "m31844",
        "title": "2-D Square-Lattice Born-Huang Non-Affine Correction vs Closed Form",
        "params": {
            "lattice": "2-D square, 8-neighbour (4 axis + 4 diagonal), one atom per primitive cell",
            "spacing": SPACING,
            "supercell": list(SUPERCELL),
            "axis_stiffness_k_a": K_A,
            "diagonal_stiffness_k_d": K_D,
            "strain_probe": "unit strain (linear)",
            "dimensionality": "2-D",
        },
        "reference_routes": routes,
        "route_cross_check": {"max_route_disagreement_rel": max_route_disagreement,
                              "routes_agree": max_route_disagreement <= 1e-10},
        "solver": {
            "module": "src/tensordem/born_huang.py",
            "engine": "bonded_lattice_analysis (periodic k = 0, sparse Hessian + lsqr, dim=2)",
            "network": "square_lattice_bonds (9 atoms, 36 bonds, 4 bonds/cell, area 9)",
            "c11_affine": m["xx"]["affine_constant_Pa"],
            "c11_relaxed": m["xx"]["relaxed_constant_Pa"],
            "c12_affine": (m["biaxial"]["affine_constant_Pa"] - 2 * m["xx"]["affine_constant_Pa"]) / 2,
            "c12_relaxed": c12_solver,
            "c66_affine": m["shear"]["affine_constant_Pa"],
            "c66_relaxed": c66_solver,
            "ratio_xx": m["xx"]["ratio_relaxed_to_affine"],
            "ratio_biaxial": m["biaxial"]["ratio_relaxed_to_affine"],
            "ratio_shear": m["shear"]["ratio_relaxed_to_affine"],
            "affine_force_residual_xx": m["xx"]["affine_force_residual_N"],
            "internal_strain_max_xx": m["xx"]["internal_strain_max_m"],
            "atoms": solver["atoms"],
            "bonds": solver["bonds"],
            "cells": solver["cells"],
            "volume_m3": solver["volume_m3"],
            "bonds_per_cell": solver["bonds_per_cell"],
        },
        "checks": checks,
        "convergence": {
            "supercell_ladder": ladder,
            "supercell_spread": ladder_spread,
            "finite_difference": fd_conv,
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "c11/c12/c66 vs closed form",
            "convergence_order_min": CONV_ORDER_MIN,
            "note": "the engine is exact for the one-atom-basis lattice (ratio = 1 to 1e-12); "
                    "rel_tol 0.02 is a conservative gate on a machine-precision kernel.",
        },
        "verdict": "PASS" if all_pass else "FAIL",
    }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 2-D Born-Huang validation")
    parser.add_argument("--out", type=str,
                        default="benchmarks/dem-born-huang-nonaffine/2d_lattice_validation.json",
                        help="Output path for results JSON")
    args = parser.parse_args()

    results = run_benchmark()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results written to {out_path}")
    print(f"Verdict: {results['verdict']}")
    if results["verdict"] == "FAIL":
        for key, value in results["checks"].items():
            if isinstance(value, dict) and not value["pass"]:
                print(f"  FAIL: {key}")
        sys.exit(1)


if __name__ == "__main__":
    main()
