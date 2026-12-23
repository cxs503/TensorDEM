#!/usr/bin/env python3
"""Benchmark runner: DEM-KOZENY-DIRECT-MEASURE.

Direct measurement of the Kozeny constant C(φ) from DEM sphere packings:
pore-scale D3Q19 lattice-Boltzmann Stokes flow through a DEM-generated
monodisperse packing, inversion of the Kozeny--Carman equation

    C = phi^3 d^2 / (k_int (1 - phi)^2)

at five porosities (0.32, 0.36, 0.40, 0.44, 0.48).  The classical value
C = 180 (Kozeny 1927, k0 = 5) is the comparison yardstick; the gate is
|C_measured - 180| / 180 <= 0.15 at each porosity.

Usage:
    python benchmarks/DEM-KOZENY-DIRECT-MEASURE/run.py [--output DIR]
        [--n-particles N] [--cells-per-diameter D] [--max-steps S]
        [--mission-id MID] [--round R]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

# Add workspace src to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tensordem.kozeny_direct import (  # noqa: E402
    KOZENY_CONSTANT_CLASSICAL,
    KozenyDirectConfig,
    kozeny_constant_sweep,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="artifacts/DEM-KOZENY-DIRECT-MEASURE")
    ap.add_argument("--n-particles", type=int, default=100)
    ap.add_argument("--cells-per-diameter", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=5000)
    ap.add_argument("--rtol", type=float, default=1.0e-6)
    ap.add_argument("--dtype", default="float64")
    ap.add_argument("--blending", default="simple")
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--porosities", default=None,
                    help="comma-separated porosity list (overrides case.json)")
    ap.add_argument("--verdict-out", default=None,
                    help="verdict.json path (default: benchmark dir)")
    ap.add_argument("--mission-id", default="m34638")
    ap.add_argument("--round", type=int, default=1)
    args = ap.parse_args()

    case_path = Path(__file__).parent / "case.json"
    case = json.loads(case_path.read_text())
    if args.porosities:
        porosities = [float(x) for x in args.porosities.split(",")]
    else:
        porosities = case["params"]["porosities"]
    C = case["params"]["kozeny_constant_C_classical"]
    d_phys = case["params"]["particle_diameter_m"]
    rel_tol = case["tolerance"]["rel_tol"]

    cfg = KozenyDirectConfig(
        n_particles=args.n_particles,
        d_phys=d_phys,
        d_lat=args.cells_per_diameter,
        seed=args.seed,
        tau0=case["params"]["lbm_tau0"],
        F_lat=1.0e-6,
        max_steps=args.max_steps,
        rtol=args.rtol,
        dtype=args.dtype,
        blending=args.blending,
        C_classical=C,
    )

    print(f"=== DEM-KOZENY-DIRECT-MEASURE ===")
    print(f"porosities: {porosities}")
    print(f"C_classical: {C}")
    print(f"n_particles: {args.n_particles}")
    print(f"cells_per_diameter: {args.cells_per_diameter}")
    print(f"max_steps: {args.max_steps}")
    print()

    t_start = time.time()
    results = kozeny_constant_sweep(porosities, cfg)
    wall_total = time.time() - t_start

    for r in results:
        print(f"phi={r['porosity']:.2f}: C={r['C_measured']:.1f} "
              f"(rel_err={r['rel_error']:.3f}, pass={r['pass']}) "
              f"[steps={r['steps']}, conv={r['converged']}, "
              f"wall={r['wall_time_s']:.1f}s]")

    all_pass = all(r["pass"] for r in results)
    verdict = "PASS" if all_pass else "FAIL"

    # ---- write results.json ----
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_json = {
        "case": case["code"],
        "mission_id": args.mission_id,
        "round": args.round,
        "params": {
            "porosities": porosities,
            "kozeny_constant_C_classical": C,
            "particle_diameter_m": d_phys,
            "n_particles": args.n_particles,
            "cells_per_diameter": args.cells_per_diameter,
            "max_steps": args.max_steps,
            "rtol": args.rtol,
            "dtype": args.dtype,
            "blending": args.blending,
            "seed": args.seed,
            "lbm_tau0": case["params"]["lbm_tau0"],
        },
        "per_porosity": [
            {
                "porosity": r["porosity"],
                "porosity_lattice": r["porosity_lattice"],
                "k_int_m2": r["k_int_m2"],
                "C_measured": r["C_measured"],
                "C_classical": r["C_classical"],
                "rel_error": r["rel_error"],
                "pass": r["pass"],
                "n_particles": r["n_particles"],
                "L_lat": r["L_lat"],
                "L_phys_m": r["L_phys_m"],
                "dx_m": r["dx_m"],
                "u_sup_lat": r["u_sup_lat"],
                "k_lat": r["k_lat"],
                "nu_lat": r["nu_lat"],
                "F_lat": r["F_lat"],
                "max_vel_lat": r["max_vel_lat"],
                "max_mach": r["max_mach"],
                "steps": r["steps"],
                "converged": r["converged"],
                "wall_time_s": r["wall_time_s"],
                "n_interface": r["n_interface"],
                "packing_max_overlap_over_d": r["packing_max_overlap_over_d"],
            }
            for r in results
        ],
        "wall_time_total_s": wall_total,
        "overall_pass": all_pass,
        "verdict": verdict,
    }
    with open(output_dir / "results.json", "w") as f:
        json.dump(results_json, f, indent=2)

    # ---- write verdict.json ----
    verdict_json = {
        "mission_id": args.mission_id,
        "round": args.round,
        "verdict": verdict,
        "ref": {
            f"kozeny_constant_C_phi_{r['porosity']}": C for r in results
        },
        "got": {
            f"kozeny_constant_C_phi_{r['porosity']}": r["C_measured"]
            for r in results
        },
        "rel_error": {
            f"kozeny_constant_C_phi_{r['porosity']}": r["rel_error"]
            for r in results
        },
        "tolerance": {
            "rel_tol": rel_tol,
            "quantity": "kozeny_constant_C (all porosities)",
        },
        "repro_cmd": (
            f"python benchmarks/DEM-KOZENY-DIRECT-MEASURE/run.py "
            f"--output {output_dir} --n-particles {args.n_particles} "
            f"--cells-per-diameter {args.cells_per_diameter} "
            f"--max-steps {args.max_steps} --blending {args.blending} "
            f"--seed {args.seed} --mission-id {args.mission_id} "
            f"--round {args.round}"
        ),
        "artifacts": [str(output_dir / "results.json")],
        "notes": (
            f"Verdict: {verdict} (gate: |C-180|/180 <= {rel_tol} at all porosities). "
            f"Direct measurement of the Kozeny constant C(φ) from pore-scale D3Q19 "
            f"LBM Stokes flow through {args.n_particles}-particle monodisperse DEM "
            f"packings (d_lat={args.cells_per_diameter} cells/d, "
            f"tau0={case['params']['lbm_tau0']}, blending={args.blending}). "
            f"Per-porosity C: "
            + ", ".join(f"phi={r['porosity']:.2f}: C={r['C_measured']:.1f} "
                        f"(err={r['rel_error']:.3f})" for r in results)
            + f". Overall wall time: {wall_total:.1f}s."
        ),
    }
    verdict_path = (Path(args.verdict_out) if args.verdict_out
                    else Path(__file__).parent / "verdict.json")
    with open(verdict_path, "w") as f:
        json.dump(verdict_json, f, indent=2)

    print(f"\n=== {verdict} ===")
    print(f"results -> {output_dir / 'results.json'}")
    print(f"verdict -> {verdict_path}")


if __name__ == "__main__":
    main()
