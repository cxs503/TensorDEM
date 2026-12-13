#!/usr/bin/env python3
"""Benchmark runner for DEM-3D-LATTICE-ELASTICITY.

Measures the macroscopic cubic stiffness tensor (C11, C12, C44) of a 3-D
simple-cubic bonded-sphere DEM lattice under small affine strain and compares
to the exact Cauchy-Born closed form (Born & Huang, Dynamical Theory of Crystal
Lattices, 1954).

Parameters:
    radius_m: 0.01 m
    spacing_m: 0.02 m
    bond_stiffness_N_per_m: 1000.0 N/m
    nx, ny, nz: 7 (default specimen size)

Reference values:
    C11 = 13/3 * (k/a) = 216666.67 Pa
    C12 = 7/3 * (k/a) = 116666.67 Pa
    C44 = 7/3 * (k/a) = 116666.67 Pa

Usage:
    PYTHONPATH=src python benchmarks/DEM-3D-LATTICE-ELASTICITY/run.py [--out PATH]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

# Ensure the src directory is in the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tensordem import dem3d_lattice_elastic as dle
from tensordem.dem3d import DEM3DConfig

# ---------------------------------------------------------------------------
# Default parameters for this benchmark instance
# ---------------------------------------------------------------------------
STIFFNESS = 1000.0
RADIUS = 0.01
SPACING = 2.0 * RADIUS
NX, NY, NZ = 7, 7, 7
STRAIN = 1e-6


def reference_values() -> dict[str, float]:
    """Closed-form Cauchy-Born elastic constants for the 13-neighbour lattice.

    C11 = 13k/(3a), C12 = C44 = 7k/(3a)
    """
    k, a = STIFFNESS, SPACING
    c11 = 13.0 * k / (3.0 * a)
    c12 = 7.0 * k / (3.0 * a)
    c44 = 7.0 * k / (3.0 * a)
    return {
        "C11_Pa": c11,
        "C12_Pa": c12,
        "C44_Pa": c44,
        "E_Pa": c11 - 2.0 * c12**2 / (c11 + c12),
        "nu": c12 / (c11 + c12),
        "zener": 2.0 * c44 / (c11 - c12),
        "K_Pa": (c11 + 2.0 * c12) / 3.0,
    }


def run_benchmark(
    nx: int = NX,
    ny: int = NY,
    nz: int = NZ,
    radius: float = RADIUS,
    stiffness: float = STIFFNESS,
    strain: float = STRAIN,
) -> dict:
    """Run the 3-D lattice elasticity benchmark and return results."""
    # ------------------------------------------------------------------
    # 1. Reference values (Born & Huang 1954 closed form)
    # ------------------------------------------------------------------
    ref = reference_values()
    c11_ref, c12_ref, c44_ref = ref["C11_Pa"], ref["C12_Pa"], ref["C44_Pa"]

    # ------------------------------------------------------------------
    # 2. Measured values from the solver's own bond network (affine_patch)
    # ------------------------------------------------------------------
    config = DEM3DConfig(nx=nx, ny=ny, nz=nz, radius=radius,
                         bond_stiffness=stiffness)
    measured = dle.affine_patch(config, strain=strain)
    c11_measured = measured["measured"]["C11_Pa"]
    c12_measured = measured["measured"]["C12_Pa"]
    c44_measured = measured["measured"]["C44_Pa"]

    # Derived moduli from the measured tensor.
    nu_measured = c12_measured / (c11_measured + c12_measured)
    zener_measured = 2.0 * c44_measured / (c11_measured - c12_measured)
    e_measured = c11_measured - 2.0 * c12_measured**2 / (c11_measured + c12_measured)
    k_measured = (c11_measured + 2.0 * c12_measured) / 3.0

    # ------------------------------------------------------------------
    # 3. Relative errors vs the closed form
    # ------------------------------------------------------------------
    rel_error = {
        "C11": abs(c11_measured / c11_ref - 1.0),
        "C12": abs(c12_measured / c12_ref - 1.0),
        "C44": abs(c44_measured / c44_ref - 1.0),
        "E": abs(e_measured / ref["E_Pa"] - 1.0),
        "nu": abs(nu_measured / ref["nu"] - 1.0),
        "zener": abs(zener_measured / ref["zener"] - 1.0),
        "K": abs(k_measured / ref["K_Pa"] - 1.0),
    }

    # ------------------------------------------------------------------
    # 4. Gates
    # ------------------------------------------------------------------
    rel_tol = 0.02
    pass_c11 = rel_error["C11"] <= rel_tol
    pass_c12 = rel_error["C12"] <= rel_tol
    pass_c44 = rel_error["C44"] <= rel_tol
    pass_nu = rel_error["nu"] <= 1e-9
    pass_zener = rel_error["zener"] <= 1e-9
    all_pass = all([pass_c11, pass_c12, pass_c44, pass_nu, pass_zener])

    results = {
        "benchmark": "DEM-3D-LATTICE-ELASTICITY",
        "mission_id": "m31952",
        "params": {
            "nx": nx,
            "ny": ny,
            "nz": nz,
            "radius_m": radius,
            "spacing_m": SPACING,
            "bond_stiffness_N_per_m": stiffness,
            "strain_probe": strain,
            "coordination_number": 26,
            "half_space_bonds_per_node": 13,
        },
        "reference": {
            "source": "Born & Huang 1954, Cauchy-Born affine stiffness",
            "C11_Pa": c11_ref,
            "C12_Pa": c12_ref,
            "C44_Pa": c44_ref,
            "E_Pa": ref["E_Pa"],
            "nu": ref["nu"],
            "zener": ref["zener"],
            "K_Pa": ref["K_Pa"],
        },
        "measured": {
            "source": "affine_patch (solver bond-network strain-energy core estimator)",
            "C11_Pa": c11_measured,
            "C12_Pa": c12_measured,
            "C44_Pa": c44_measured,
            "E_Pa": e_measured,
            "nu": nu_measured,
            "zener": zener_measured,
            "K_Pa": k_measured,
            "core_particles": measured["core_particles"],
            "particle_count": measured["particle_count"],
            "bond_count": measured["bond_count"],
        },
        "relative_errors": rel_error,
        "checks": {
            "pass_c11_lt_2pct": pass_c11,
            "pass_c12_lt_2pct": pass_c12,
            "pass_c44_lt_2pct": pass_c44,
            "pass_nu_lt_1e-9": pass_nu,
            "pass_zener_lt_1e-9": pass_zener,
            "rel_tol": rel_tol,
            "all_pass": all_pass,
        },
        "verdict": "PASS" if all_pass else "FAIL",
    }
    return results


def main():
    parser = argparse.ArgumentParser(description="Run DEM-3D-LATTICE-ELASTICITY benchmark")
    parser.add_argument("--out", type=str,
                        default="benchmarks/DEM-3D-LATTICE-ELASTICITY/results.json",
                        help="Output path for results JSON")
    args = parser.parse_args()

    results = run_benchmark()
    all_pass = results["checks"]["all_pass"]

    # Create output directory if it doesn't exist
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Write results JSON (raw data, zero hand-copy)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    # Write the target validation artifact
    bench_dir = Path(__file__).resolve().parent
    validation_path = bench_dir / "cubic_lattice_validation.json"
    with open(validation_path, "w") as f:
        json.dump(results, f, indent=2)

    # Write verdict.json (PASS/FAIL summary)
    verdict = {
        "mission_id": "m31952",
        "round": 1,
        "verdict": results["verdict"],
        "ref": {
            "C11_Pa": results["reference"]["C11_Pa"],
            "C12_Pa": results["reference"]["C12_Pa"],
            "C44_Pa": results["reference"]["C44_Pa"],
            "nu": results["reference"]["nu"],
            "zener": results["reference"]["zener"],
        },
        "got": {
            "C11_Pa": results["measured"]["C11_Pa"],
            "C12_Pa": results["measured"]["C12_Pa"],
            "C44_Pa": results["measured"]["C44_Pa"],
            "nu": results["measured"]["nu"],
            "zener": results["measured"]["zener"],
        },
        "rel_error": results["relative_errors"],
        "tolerance": {
            "rel_tol": 0.02,
            "quantity": "C11",
            "secondary_gate": "measured Cij within 2% of closed form; nu = 0.35 and Zener = 7/3 to < 1e-9."
        },
        "repro_cmd": f"cd /root/tp-agent/work/m31952 && PYTHONPATH=src python benchmarks/DEM-3D-LATTICE-ELASTICITY/run.py --out benchmarks/DEM-3D-LATTICE-ELASTICITY/results.json",
        "artifacts": [
            "benchmarks/DEM-3D-LATTICE-ELASTICITY/case.json",
            "benchmarks/DEM-3D-LATTICE-ELASTICITY/run.py",
            "benchmarks/DEM-3D-LATTICE-ELASTICITY/results.json",
            "benchmarks/DEM-3D-LATTICE-ELASTICITY/cubic_lattice_validation.json"
        ],
        "notes": f"Verdict: {results['verdict']}. All checks passed." if all_pass else f"Verdict: {results['verdict']}. Failed checks: {[k for k, v in results['checks'].items() if isinstance(v, bool) and not v]}"
    }
    with open(bench_dir / "verdict.json", "w") as f:
        json.dump(verdict, f, indent=2)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
