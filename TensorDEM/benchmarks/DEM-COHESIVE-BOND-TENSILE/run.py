#!/usr/bin/env python3
"""
TensorDEM Benchmark: DEM-COHESIVE-BOND-TENSILE
Cohesive Bond (BPM) Tensile Pull-Off

Two particles joined by a BPM cohesive bond are pulled apart at constant velocity.
The bond breaks when normal stress reaches sigma_n_max.

Analytical reference:
  delta_break = sigma_n_max * area / kn
  fn_at_break = sigma_n_max * area

Tests: cohesive_bond.py force-accumulation + failure-threshold path.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

# Ensure TensorDEM is importable from the parent of the TensorDEM package root
# Script location: TensorDEM/benchmarks/DEM-COHESIVE-BOND-TENSILE/run.py
# Need 4 dirname calls to get from script to work directory (parent of TensorDEM)
_work_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _work_dir not in sys.path:
    sys.path.insert(0, _work_dir)

from TensorDEM.core.particle import Particle
from TensorDEM.models.cohesive_bond import CohesiveBond


def run_benchmark(kn, ks, sigma_n_max, sigma_s_max, contact_area,
                  pull_velocity, particle_radius, dt, n_steps_max,
                  seed=42):
    """
    Simulate tensile pull-off of two bonded particles.

    Returns dict with delta_at_break, fn_at_break, t_break, and full history.
    """
    rng = np.random.default_rng(seed)

    # Create two particles
    p1 = Particle(pid=0, x=0.0, y=0.0, z=0.0,
                  radius=particle_radius, density=2500.0)
    p2 = Particle(pid=1, x=0.0, y=0.0, z=0.0,
                  radius=particle_radius, density=2500.0)

    # Initial separation: particles touching (center-to-center = 2*radius)
    initial_separation = 2.0 * particle_radius

    # Create cohesive bond
    bond = CohesiveBond(
        bond_id=0,
        pid1=0,
        pid2=1,
        kn=kn,
        ks=ks,
        sigma_n_max=sigma_n_max,
        sigma_s_max=sigma_s_max,
        area=contact_area,
    )

    # Track history
    delta_history = []
    fn_history = []
    broken = False
    delta_at_break = None
    fn_at_break = None
    t_break = None

    # Pull p2 in +z direction at constant velocity
    # The bond normal is along z-axis (from p1 to p2)
    # Normal displacement increment per step = pull_velocity * dt
    delta_n_increment = pull_velocity * dt

    t = 0.0
    for step in range(n_steps_max):
        # Move p2
        p2.z += pull_velocity * dt

        # Update bond (no tangential displacement in pure tension)
        # The bond internally accumulates delta_n from the increment
        bond.update(delta_n_increment, 0.0, 0.0, 0.0)

        # Record bond's internal state (not computed from positions)
        delta_history.append(bond.delta_n)
        fn_history.append(bond.fn)

        # Check if bond broke
        if bond.broken and not broken:
            broken = True
            delta_at_break = bond.delta_n
            fn_at_break = bond.fn
            t_break = t

        t += dt

        if broken:
            break

    return {
        "delta_at_break": delta_at_break,
        "fn_at_break": fn_at_break,
        "t_break": t_break,
        "n_steps": step + 1,
        "bond_broken": broken,
        "delta_history": delta_history,
        "fn_history": fn_history,
    }


def main():
    parser = argparse.ArgumentParser(
        description="DEM-COHESIVE-BOND-TENSILE benchmark"
    )
    parser.add_argument("--kn", type=float, default=1e6,
                        help="Normal stiffness (N/m)")
    parser.add_argument("--sigma-n-max", type=float, default=1e5,
                        help="Normal strength (Pa)")
    parser.add_argument("--sigma-s-max", type=float, default=1e5,
                        help="Shear strength (Pa)")
    parser.add_argument("--ks", type=float, default=5e5,
                        help="Shear stiffness (N/m)")
    parser.add_argument("--contact-area", type=float, default=7.854e-5,
                        help="Contact area (m^2)")
    parser.add_argument("--v", type=float, default=0.01,
                        help="Pull velocity (m/s)")
    parser.add_argument("--radius", type=float, default=0.01,
                        help="Particle radius (m)")
    parser.add_argument("--dt", type=float, default=1e-8,
                        help="Time step (s)")
    parser.add_argument("--n-steps", type=int, default=200000,
                        help="Maximum number of steps")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--out", type=str, default="results.json",
                        help="Output file path")
    args = parser.parse_args()

    print("=" * 70)
    print("TensorDEM Benchmark: DEM-COHESIVE-BOND-TENSILE")
    print("=" * 70)
    print(f"kn = {args.kn:.1e} N/m")
    print(f"ks = {args.ks:.1e} N/m")
    print(f"sigma_n_max = {args.sigma_n_max:.1e} Pa")
    print(f"sigma_s_max = {args.sigma_s_max:.1e} Pa")
    print(f"contact_area = {args.contact_area:.6e} m^2")
    print(f"pull_velocity = {args.v:.2e} m/s")
    print(f"particle_radius = {args.radius:.2e} m")
    print(f"dt = {args.dt:.2e} s")
    print(f"n_steps_max = {args.n_steps}")
    print()

    # Analytical reference values
    area = args.contact_area
    ref_delta_break = args.sigma_n_max * area / args.kn
    ref_fn_break = args.sigma_n_max * area

    print(f"Analytical reference:")
    print(f"  delta_break = sigma_n_max * area / kn = {ref_delta_break:.6e} m")
    print(f"  fn_at_break = sigma_n_max * area = {ref_fn_break:.6f} N")
    print()

    t0 = time.time()
    result = run_benchmark(
        kn=args.kn,
        ks=args.ks,
        sigma_n_max=args.sigma_n_max,
        sigma_s_max=args.sigma_s_max,
        contact_area=args.contact_area,
        pull_velocity=args.v,
        particle_radius=args.radius,
        dt=args.dt,
        n_steps_max=args.n_steps,
        seed=args.seed,
    )
    elapsed = time.time() - t0

    print(f"Simulation result:")
    print(f"  Bond broken: {result['bond_broken']}")
    print(f"  n_steps: {result['n_steps']}")
    print(f"  delta_at_break = {result['delta_at_break']:.6e} m")
    print(f"  fn_at_break = {result['fn_at_break']:.6f} N")
    print(f"  t_break = {result['t_break']:.6e} s")
    print(f"  wall_clock = {elapsed:.3f} s")
    print()

    # Compute relative errors
    if result['delta_at_break'] is not None:
        rel_err_delta = abs(result['delta_at_break'] - ref_delta_break) / abs(ref_delta_break)
    else:
        rel_err_delta = float('inf')

    if result['fn_at_break'] is not None:
        rel_err_fn = abs(result['fn_at_break'] - ref_fn_break) / abs(ref_fn_break)
    else:
        rel_err_fn = float('inf')

    tol = 0.05  # 5% tolerance
    print(f"Relative errors:")
    print(f"  delta_at_break: {rel_err_delta:.6e} (tol={tol}) {'PASS' if rel_err_delta <= tol else 'FAIL'}")
    print(f"  fn_at_break:    {rel_err_fn:.6e} (tol={tol}) {'PASS' if rel_err_fn <= tol else 'FAIL'}")
    print()

    # Verdict
    all_pass = (result['bond_broken'] and
                rel_err_delta <= tol and
                rel_err_fn <= tol)
    verdict = "PASS" if all_pass else "FAIL"
    print(f"Verdict: {verdict}")

    # Build output
    output = {
        "case": "DEM-COHESIVE-BOND-TENSILE",
        "round": 1,
        "engine": "TensorDEM CohesiveBond (BPM) + custom pull-off driver",
        "params": {
            "kn": args.kn,
            "ks": args.ks,
            "sigma_n_max": args.sigma_n_max,
            "sigma_s_max": args.sigma_s_max,
            "contact_area": args.contact_area,
            "pull_velocity": args.v,
            "particle_radius": args.radius,
            "dt": args.dt,
            "n_steps_max": args.n_steps,
            "seed": args.seed,
        },
        "reference": {
            "delta_at_break": ref_delta_break,
            "fn_at_break": ref_fn_break,
            "formula": "delta_break = sigma_n_max * area / kn; fn_at_break = sigma_n_max * area",
        },
        "got": {
            "delta_at_break": result['delta_at_break'],
            "fn_at_break": result['fn_at_break'],
            "t_break": result['t_break'],
            "n_steps": result['n_steps'],
            "bond_broken": result['bond_broken'],
        },
        "rel_error": {
            "delta_at_break": rel_err_delta,
            "fn_at_break": rel_err_fn,
        },
        "tolerance": {
            "rel_tol": tol,
        },
        "verdict": verdict,
        "wall_clock_s": elapsed,
        "notes": "",
    }

    # Save results
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {args.out}")

    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
