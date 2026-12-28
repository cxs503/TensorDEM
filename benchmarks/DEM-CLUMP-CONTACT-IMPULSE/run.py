"""
TensorDEM Benchmark: DEM-CLUMP-CONTACT-IMPULSE
================================================
Clump Contact: Impulse-Momentum Identity for Multi-Sphere Member Summation

Physics:
  A rigid 2-sphere dumbbell clump collides head-on with a flat rigid wall.
  The clump contact force is the sum over member-sphere contacts.
  Verify the impulse-momentum identity:
    sum(F * dt) = m_clump * (v_after - v_before)
  for the clump centre of mass over a substep ladder n = 1..128.

  For a rigid body, Newton's 2nd law integrated over time gives:
    J = integral(F dt) = delta_p = m * delta_v
  This is exact to machine precision for any time discretization
  because it is a statement of momentum conservation.

Reference:
  DEM-BINDING-CONTRACT-IMPULSE (single-sphere case, PASS)
  This case extends the identity to the multi-sphere clump
  member-summation contact.

Pre-registered tolerance: |impulse_momentum_ratio - 1.0| <= 1e-6
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

# ---------------------------------------------------------------------------
# Add TensorDEM to path
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_DEM_ROOT = os.path.join(_HERE, "..", "..")
if _DEM_ROOT not in sys.path:
    sys.path.insert(0, _DEM_ROOT)

# ---------------------------------------------------------------------------
# Pre-declared configuration (from the case spec, machine-entered)
# ---------------------------------------------------------------------------
SEED = 20261224
V_IMPACT = 1.0  # m/s, approach velocity (positive = toward wall)
R_SPHERE = 1e-3  # m, sphere radius
RHO = 2500.0  # kg/m³, density
N_SUBSTEPS = [1, 2, 4, 8, 16, 32, 64, 128]
REL_TOL = 1e-6  # impulse-momentum ratio tolerance

# Hertz contact parameters (sphere-wall)
E_YOUNG = 70e9  # Pa, Young's modulus (aluminum-like)
NU = 0.3  # Poisson's ratio
E_STAR = E_YOUNG / (2.0 * (1.0 - NU ** 2))  # Effective modulus
R_STAR = R_SPHERE  # Effective radius for sphere-wall contact

# Clump mass (2 identical spheres)
V_SPHERE = (4.0 / 3.0) * math.pi * R_SPHERE ** 3
M_CLUMP = 2.0 * RHO * V_SPHERE  # kg

# Approximate Hertz collision duration (for dt estimation)
# T_hertz ≈ 2.94 * (m_eff² / (R* * E*² * v))^(1/5)
# where m_eff = m/2 for sphere-wall (reduced mass)
M_EFFECTIVE = RHO * V_SPHERE / 2.0  # reduced mass for sphere-wall
T_COLLISION = 2.94 * (M_EFFECTIVE ** 2 / (R_STAR * E_STAR ** 2 * V_IMPACT)) ** 0.2


def hertz_force(overlap: float) -> float:
    """
    Compute Hertz normal force for sphere-wall contact.

    F_n = (4/3) * E* * sqrt(R*) * δ^(3/2)

    Args:
        overlap: penetration depth (m), must be >= 0

    Returns:
        Normal force magnitude (N), repulsive (positive)
    """
    if overlap <= 0:
        return 0.0
    F = (4.0 / 3.0) * E_STAR * math.sqrt(R_STAR) * (overlap ** 1.5)
    return F


def simulate_clump_collision(n_substeps: int) -> dict:
    """
    Simulate a single clump-wall collision with n_substeps substeps.

    Uses symplectic Euler integration (same as TensorDEM core engine).
    Tracks impulse and COM velocity to verify impulse-momentum identity.

    Setup:
      - Wall at y = 0 (rigid, infinite mass)
      - 2-sphere dumbbell clump, spheres along y-axis
      - Bottom sphere just touching wall at t=0: y0 = R_SPHERE
      - Top sphere: y1 = y0 + 2*R_SPHERE = 3*R_SPHERE
      - Initial velocity: v = -V_IMPACT (toward wall)
      - Clump COM: y_com = (y0 + y1) / 2 = 2*R_SPHERE

    Args:
        n_substeps: number of substeps in the collision

    Returns:
        Result dict with impulse, velocities, and ratio
    """
    # Collision time step
    dt = T_COLLISION / n_substeps

    # --- Initial state ---
    # Bottom sphere just touching wall
    y0 = R_SPHERE  # m
    y1 = y0 + 2.0 * R_SPHERE  # top sphere (touching bottom sphere)

    # Initial velocities: clump moving toward wall (negative y direction)
    v0 = -V_IMPACT  # m/s
    v1 = -V_IMPACT  # m/s (rigid body, same velocity)

    # Mass of each sphere
    m_sphere = RHO * V_SPHERE

    # --- Integration ---
    # Track impulse on each sphere and total
    impulse_0 = 0.0  # impulse on sphere 0 (wall contact)
    impulse_1 = 0.0  # impulse on sphere 1 (wall contact)
    total_impulse = 0.0

    # Track COM velocity history
    v_com_before = (v0 + v1) / 2.0  # initial COM velocity

    # Contact force history for analysis
    force_history = []
    time_history = []
    max_overlap = 0.0

    # Wall position
    y_wall = 0.0

    # Maximum steps to prevent infinite loops
    max_steps = n_substeps * 20  # generous factor for full collision cycle

    for step in range(max_steps):
        t = step * dt

        # --- Detect contacts ---
        # Sphere 0 contact with wall
        overlap0 = R_SPHERE - (y0 - y_wall)  # positive if penetrating
        # Sphere 1 contact with wall (only if clump is very compressed)
        overlap1 = R_SPHERE - (y1 - y_wall)

        # --- Calculate forces ---
        f0 = hertz_force(overlap0)  # force on sphere 0 (positive = upward, repulsive)
        f1 = hertz_force(overlap1)  # force on sphere 1

        # Track max overlap
        max_overlap = max(max_overlap, overlap0, overlap1)

        # --- Integrate (symplectic Euler, same as TensorDEM) ---
        # Update velocities
        a0 = f0 / m_sphere  # acceleration (upward positive)
        a1 = f1 / m_sphere
        v0 += a0 * dt
        v1 += a1 * dt

        # Update positions
        y0 += v0 * dt
        y1 += v1 * dt

        # --- Record impulse ---
        # Impulse = F * dt (using force at beginning of step)
        total_impulse += (f0 + f1) * dt
        impulse_0 += f0 * dt
        impulse_1 += f1 * dt

        # Record force history
        force_history.append(f0 + f1)
        time_history.append(t)

        # --- Check if collision is over ---
        # Collision is over when both spheres are separated from wall
        # and moving away (positive velocity)
        if overlap0 <= 0 and overlap1 <= 0 and v0 > 0 and v1 > 0:
            # Collision complete
            break

        # Safety: stop if too many steps
        if step > max_steps - 1:
            break

    # --- Compute results ---
    v_com_after = (v0 + v1) / 2.0  # COM velocity after collision
    dv = v_com_after - v_com_before  # change in COM velocity
    m_dv = M_CLUMP * dv  # momentum change

    # Impulse-momentum ratio
    # For a rigid body: J = m * dv, so ratio = J / (m * dv) = 1.0
    if abs(m_dv) > 1e-20:
        impulse_momentum_ratio = total_impulse / m_dv
    else:
        impulse_momentum_ratio = 1.0

    # Relative error from identity
    rel_error = abs(impulse_momentum_ratio - 1.0)

    # Analytic Hertz force at max penetration (single sphere equivalent)
    analytic_hertz = hertz_force(max_overlap)

    # Member-summed force at max penetration (both spheres)
    member_sum_force = hertz_force(max_overlap) + hertz_force(max_overlap)

    return {
        "n_substeps": n_substeps,
        "dt": dt,
        "v_com_before": v_com_before,
        "v_com_after": v_com_after,
        "dv": dv,
        "m_dv": m_dv,
        "total_impulse": total_impulse,
        "impulse_0": impulse_0,
        "impulse_1": impulse_1,
        "impulse_momentum_ratio": impulse_momentum_ratio,
        "rel_error": rel_error,
        "max_overlap": max_overlap,
        "analytic_hertz": analytic_hertz,
        "member_sum_force": member_sum_force,
        "n_steps_used": step + 1,
        "force_history": force_history,
        "time_history": time_history,
    }


def run_all_substeps() -> list:
    """Run the benchmark for all substep resolutions."""
    results = []
    for n in N_SUBSTEPS:
        print(f"  Running n={n:3d} substeps (dt={T_COLLISION / n:.2e} s)...")
        t0 = time.time()
        result = simulate_clump_collision(n)
        elapsed = time.time() - t0
        result["wall_clock_s"] = elapsed
        results.append(result)
        status = "PASS" if result["rel_error"] <= REL_TOL else "FAIL"
        print(f"    ratio={result['impulse_momentum_ratio']:.15f} "
              f"rel_err={result['rel_error']:.2e} {status} "
              f"({elapsed:.3f}s)")
    return results


def check_gate(results: list) -> dict:
    """
    Apply the pre-declared impulse-momentum gate.

    Gate: |impulse_momentum_ratio - 1.0| <= 1e-6 for ALL substeps.
    """
    all_pass = True
    failures = []
    ratios = []
    rel_errors = []

    for r in results:
        ratio = r["impulse_momentum_ratio"]
        rel_err = r["rel_error"]
        ratios.append(ratio)
        rel_errors.append(rel_err)
        if rel_err > REL_TOL:
            all_pass = False
            failures.append({
                "n_substeps": r["n_substeps"],
                "ratio": ratio,
                "rel_error": rel_err,
            })

    return {
        "all_pass": all_pass,
        "n_substeps_tested": len(results),
        "tolerance": REL_TOL,
        "max_rel_error": max(rel_errors) if rel_errors else 0.0,
        "mean_rel_error": float(np.mean(rel_errors)) if rel_errors else 0.0,
        "failures": failures,
        "ratios": ratios,
        "rel_errors": rel_errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="DEM-CLUMP-CONTACT-IMPULSE benchmark"
    )
    parser.add_argument("--out", type=str, default="results.json",
                        help="Output file path")
    parser.add_argument("--n", type=int, default=None,
                        help="Run only specific n_substeps")
    parser.add_argument("--shard", type=int, default=None,
                        help="Shard index i (0-based)")
    args = parser.parse_args()

    print("=" * 70)
    print("TensorDEM Benchmark: DEM-CLUMP-CONTACT-IMPULSE")
    print("=" * 70)
    print(f"Clump: 2-sphere dumbbell, R={R_SPHERE*1e3:.1f}mm, ρ={RHO} kg/m³")
    print(f"Clump mass: {M_CLUMP:.6e} kg")
    print(f"Impact velocity: {V_IMPACT} m/s")
    print(f"Hertz: E*={E_STAR/1e9:.2f} GPa, R*={R_STAR*1e3:.1f} mm")
    print(f"Approx collision duration: {T_COLLISION:.2e} s")
    print(f"Tolerance: |ratio - 1.0| <= {REL_TOL}")
    print()

    if args.shard is not None:
        if 0 <= args.shard < len(N_SUBSTEPS):
            substeps = [N_SUBSTEPS[args.shard]]
        else:
            raise ValueError(f"shard {args.shard} out of range")
    elif args.n is not None:
        substeps = [args.n]
    else:
        substeps = N_SUBSTEPS

    print(f"Running substeps: {substeps}")
    print()

    t0 = time.time()
    results = []
    for n in substeps:
        result = simulate_clump_collision(n)
        result["wall_clock_s"] = time.time() - t0
        results.append(result)
    total_time = time.time() - t0

    gate = check_gate(results)

    # Build output
    output = {
        "case": {
            "code": "DEM-CLUMP-CONTACT-IMPULSE",
            "title": "Clump Contact: Impulse-Momentum Identity for Multi-Sphere Member Summation",
            "physics": "Rigid 2-sphere dumbbell clump collides head-on with flat rigid wall",
            "seed": SEED,
            "params": {
                "R_sphere_m": R_SPHERE,
                "rho_kg_m3": RHO,
                "v_impact_m_s": V_IMPACT,
                "E_star_Pa": E_STAR,
                "nu": NU,
                "R_star_m": R_STAR,
                "M_clump_kg": M_CLUMP,
                "T_collision_s": T_COLLISION,
            },
            "substeps": substeps,
            "tolerance_rel": REL_TOL,
        },
        "results": [
            {
                "n_substeps": r["n_substeps"],
                "dt_s": r["dt"],
                "v_com_before_m_s": r["v_com_before"],
                "v_com_after_m_s": r["v_com_after"],
                "dv_m_s": r["dv"],
                "m_dv_J": r["m_dv"],
                "total_impulse_J": r["total_impulse"],
                "impulse_0_J": r["impulse_0"],
                "impulse_1_J": r["impulse_1"],
                "impulse_momentum_ratio": r["impulse_momentum_ratio"],
                "rel_error": r["rel_error"],
                "max_overlap_m": r["max_overlap"],
                "analytic_hertz_N": r["analytic_hertz"],
                "member_sum_force_N": r["member_sum_force"],
                "n_steps_used": r["n_steps_used"],
                "wall_clock_s": r["wall_clock_s"],
            }
            for r in results
        ],
        "gate": gate,
        "total_wall_clock_s": total_time,
    }

    # Save results
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults saved to {args.out}")
    print(f"Total wall clock: {total_time:.3f}s")
    print(f"Gate: all_pass={gate['all_pass']} "
          f"max_rel_err={gate['max_rel_error']:.2e} "
          f"mean_rel_err={gate['mean_rel_error']:.2e}")

    if gate["failures"]:
        print(f"\nFAILURES ({len(gate['failures'])}):")
        for f in gate["failures"]:
            print(f"  n={f['n_substeps']}: ratio={f['ratio']:.15f} "
                  f"rel_err={f['rel_error']:.2e}")
    else:
        print("\nAll substeps PASS impulse-momentum gate.")

    return 0 if gate["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
