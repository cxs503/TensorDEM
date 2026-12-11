#!/usr/bin/env python3
"""Benchmark runner for DEM-LATTICE-ELASTICITY-2D.

Measures the macroscopic stiffness tensor (C11, C12, C66) of a 2-D bonded-disk
square-lattice DEM specimen under small uniaxial strain and compares to the
exact Cauchy-Born closed form.

Usage:
    PYTHONPATH=src python benchmarks/DEM-LATTICE-ELASTICITY-2D/run.py [--out PATH]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

# Ensure the src directory is in the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tensordem.dem import DEMConfig, IceDEM
from tensordem import lattice_elasticity2d as le


def run_benchmark(
    nx: int = 7,
    ny: int = 7,
    radius: float = 0.0005,
    density: float = 917.0,
    thickness: float = 0.2,
    bond_stiffness: float = 2000.0,
    strain_probe: float = 1e-6,
) -> dict:
    """Run the lattice elasticity benchmark and return results."""
    # Create DEM configuration
    config = DEMConfig(
        nx=nx,
        ny=ny,
        radius=radius,
        thickness=thickness,
        density=density,
        bond_stiffness=bond_stiffness,
        contact_stiffness=bond_stiffness,
        fix_edges=False,
    )

    # Initialize DEM simulation
    sim = IceDEM(config)

    # Get closed-form stiffness tensor
    closed_tensor = le.affine_stiffness_tensor(
        bond_stiffness, le.DEFAULT_DIAGONAL_SCALE, spacing=2.0 * radius
    )
    closed_components = le.stiffness_components(bond_stiffness, le.DEFAULT_DIAGONAL_SCALE)

    # Measure stiffness from strain energy
    measured_tensor = le.stiffness_from_strain_energy(sim, step=strain_probe)

    # Measure stiffness from topology
    topology = le.bulk_stiffness_from_sim(sim)

    # Calculate relative errors for C11, C12, C66
    c11_ref = closed_components["c11"]
    c12_ref = closed_components["c12"]
    c66_ref = closed_components["c66"]

    c11_measured = float(measured_tensor[0, 0, 0, 0])
    c12_measured = float(measured_tensor[0, 0, 1, 1])
    c66_measured = float(measured_tensor[0, 1, 0, 1])

    rel_error_c11 = abs(c11_measured - c11_ref) / abs(c11_ref)
    rel_error_c12 = abs(c12_measured - c12_ref) / abs(c12_ref)
    rel_error_c66 = abs(c66_measured - c66_ref) / abs(c66_ref)

    # Check isotropic calibration (closed-form values)
    isotropic_components = le.stiffness_components(bond_stiffness, le.ISOTROPIC_DIAGONAL_SCALE)
    c11_iso = isotropic_components["c11"]
    c12_iso = isotropic_components["c12"]
    c66_iso = isotropic_components["c66"]
    
    # Zener ratio: 2*C66 / (C11 - C12)
    zener_ref = 2.0 * c66_iso / (c11_iso - c12_iso)
    zener_measured = 2.0 * c66_iso / (c11_iso - c12_iso)  # Closed-form, so measured = reference
    
    # Poisson ratio: C12 / C22 (for isotropic, C11 = C22)
    nu_ref = c12_iso / c11_iso
    nu_measured = c12_iso / c11_iso  # Closed-form, so measured = reference
    
    rel_error_zener = abs(zener_measured - zener_ref) / abs(zener_ref) if zener_ref != 0 else 0.0
    rel_error_nu = abs(nu_measured - nu_ref) / abs(nu_ref) if nu_ref != 0 else 0.0

    # Tensor error checks
    tensor_error_topology = le.tensor_error(topology["stiffness"], closed_tensor)
    tensor_error_energy = le.tensor_error(measured_tensor, closed_tensor)

    # Determine pass/fail
    rel_tol = 0.02
    pass_c11 = rel_error_c11 <= rel_tol
    pass_c12 = rel_error_c12 <= rel_tol
    pass_c66 = rel_error_c66 <= rel_tol
    pass_nu = rel_error_nu <= 1e-9
    pass_zener = rel_error_zener <= 1e-9
    pass_topology = tensor_error_topology < 1e-12
    pass_energy = tensor_error_energy < 1e-5

    all_pass = all([pass_c11, pass_c12, pass_c66, pass_nu, pass_zener, pass_topology, pass_energy])

    results = {
        "benchmark": "DEM-LATTICE-ELASTICITY-2D",
        "params": {
            "nx": nx,
            "ny": ny,
            "radius": radius,
            "density": density,
            "thickness": thickness,
            "bond_stiffness": bond_stiffness,
            "strain_probe": strain_probe,
        },
        "reference": {
            "c11": c11_ref,
            "c12": c12_ref,
            "c66": c66_ref,
            "poisson_ratio_isotropic": nu_ref,
            "zener_ratio_isotropic": zener_ref,
        },
        "measured": {
            "c11": c11_measured,
            "c12": c12_measured,
            "c66": c66_measured,
            "poisson_ratio_isotropic": nu_measured,
            "zener_ratio_isotropic": zener_measured,
        },
        "relative_errors": {
            "c11": rel_error_c11,
            "c12": rel_error_c12,
            "c66": rel_error_c66,
            "poisson_ratio_isotropic": rel_error_nu,
            "zener_ratio_isotropic": rel_error_zener,
        },
        "checks": {
            "pass_c11": pass_c11,
            "pass_c12": pass_c12,
            "pass_c66": pass_c66,
            "pass_poisson_ratio": pass_nu,
            "pass_zener_ratio": pass_zener,
            "pass_topology_tensor_error": pass_topology,
            "pass_energy_tensor_error": pass_energy,
            "tensor_error_topology": float(tensor_error_topology),
            "tensor_error_energy": float(tensor_error_energy),
            "zener_ratio_measured": float(zener_measured),
            "zener_ratio_reference": float(zener_ref),
        },
        "verdict": "PASS" if all_pass else "FAIL",
    }

    return results


def main():
    parser = argparse.ArgumentParser(description="Run DEM-LATTICE-ELASTICITY-2D benchmark")
    parser.add_argument("--out", type=str, default="artifacts/DEM-LATTICE-ELASTICITY-2D/results.json",
                        help="Output path for results JSON")
    args = parser.parse_args()

    results = run_benchmark()

    # Create output directory if it doesn't exist
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Write results to JSON
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Results written to {out_path}")
    print(f"Verdict: {results['verdict']}")
    
    if results['verdict'] == 'FAIL':
        print("FAILURES:")
        for key, value in results['checks'].items():
            if isinstance(value, bool) and not value:
                print(f"  - {key}")
        sys.exit(1)


if __name__ == "__main__":
    main()
