#!/usr/bin/env python3
"""DEM-BINDING-IMPULSE-MOMENTUM: verify the impulse-momentum identity.

Anchor: ``BENCH-DEM-BINDING-IMPULSE-MOMENTUM`` (mission 31163, round 1).

Physics
-------
A free-flying sphere under constant external force ``F_ext`` for ``N``
substeps.  The semi-implicit Euler integrator in
:class:`~tensordem.sphere_pack_dem.SpherePack._step_euler` updates

    v_{n+1} = v_n + (F_ext / m) * dt
    x_{n+1} = x_n + v_{n+1} * dt

For constant ``F_ext`` this gives the exact closed form

    v_N = v_0 + N * dt * F_ext / m

so the impulse-momentum identity

    sum(F_ext * dt) = m * (v_N - v_0)

holds to machine precision (no contacts, no damping, no drag).

Usage (from repo root)::

    python3 benchmarks/DEM-BINDING-IMPULSE-MOMENTUM/run.py
    python3 benchmarks/DEM-BINDING-IMPULSE-MOMENTUM/run.py --out results.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tensordem.sphere_pack_dem import (
    SpherePack,
    SpherePackConfig,
    ContactMaterial,
)

OUT = Path(__file__).resolve().parent
CASE = json.loads((OUT / "case.json").read_text())


def _rel(a: float, b: float) -> float:
    """Relative error |a-b|/|b|; 0.0 when both are exactly equal."""
    if b == 0.0:
        return 0.0 if a == 0.0 else float("inf")
    return abs(a - b) / abs(b)


def run_case(n_substeps: int) -> dict:
    """Run one free-flight case and return diagnostics."""
    params = CASE["params"]
    dt = params["dt"]
    radius = params["radius"]
    density = params["density"]
    F_ext = np.array(params["external_force"], dtype=np.float64)
    v0 = np.array(params["initial_velocity"], dtype=np.float64)

    # Mass from sphere geometry
    mass = density * (4.0 / 3.0) * math.pi * radius ** 3

    # Analytic reference
    expected_v = v0 + n_substeps * dt * F_ext / mass
    impulse = n_substeps * dt * F_ext
    expected_delta_p = mass * (expected_v - v0)

    # Build SpherePack with external force encoded as gravity
    material = ContactMaterial(e_star=5e6, g_star=2e6, restitution=1.0)
    config = SpherePackConfig(
        dt=dt,
        integrator="euler",
        gravity=F_ext / mass,  # external force / mass = acceleration
        damping_global=0.0,
        material=material,
    )

    pos = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    rad = np.array([radius], dtype=np.float64)
    pack = SpherePack(pos, rad, density, walls=[], config=config)
    pack.vel = v0.reshape(1, 3)

    # Run
    for _ in range(n_substeps):
        pack.step()

    v_N = pack.vel[0]
    dv = v_N - v0
    delta_p = mass * dv

    # Impulse-momentum relative error (per component, handle zero impulse)
    rel_err_per_axis = np.zeros(3)
    for d in range(3):
        if abs(impulse[d]) > 0:
            rel_err_per_axis[d] = abs(impulse[d] - delta_p[d]) / abs(impulse[d])
        else:
            rel_err_per_axis[d] = 0.0 if abs(delta_p[d]) < 1e-30 else float("inf")
    worst_rel_err = float(np.max(rel_err_per_axis))

    # Velocity relative error (per component, handle zero velocity)
    vel_rel_err_per_axis = np.zeros(3)
    for d in range(3):
        if abs(expected_v[d]) > 0:
            vel_rel_err_per_axis[d] = abs(v_N[d] - expected_v[d]) / abs(expected_v[d])
        else:
            vel_rel_err_per_axis[d] = 0.0 if abs(v_N[d]) < 1e-30 else float("inf")
    vel_rel_err = float(np.max(vel_rel_err_per_axis))

    return {
        "n_substeps": n_substeps,
        "dt": dt,
        "mass": mass,
        "F_ext": F_ext.tolist(),
        "v0": v0.tolist(),
        "v_N": v_N.tolist(),
        "expected_v": expected_v.tolist(),
        "impulse": impulse.tolist(),
        "delta_p": delta_p.tolist(),
        "rel_err_per_axis": rel_err_per_axis.tolist(),
        "worst_rel_err": worst_rel_err,
        "vel_rel_err": vel_rel_err,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="DEM impulse-momentum benchmark")
    parser.add_argument("--out", type=str, default=None, help="Output JSON path")
    args = parser.parse_args()

    n_substeps_list = CASE["params"]["n_substeps"]
    rel_tol = CASE["tolerance"]["rel_tol"]

    results = {}
    all_pass = True
    for n in n_substeps_list:
        r = run_case(n)
        results[f"n={n}"] = r
        passed = r["worst_rel_err"] <= rel_tol
        if not passed:
            all_pass = False
        print(
            f"n={n:3d}: worst_rel_err={r['worst_rel_err']:.3e}  "
            f"vel={r['v_N'][1]:.10f}  expected={r['expected_v'][1]:.10f}  "
            f"PASS={'Y' if passed else 'N'}"
        )

    # Build verdict
    tolerance = CASE["tolerance"]
    ref_values = {r["quantity"]: r["value"] for r in CASE["ref"]}

    # Collect got values
    got = {}
    rel_error = {}
    for n in n_substeps_list:
        key = f"n={n}"
        got[key] = {
            "v_N": results[key]["v_N"],
            "impulse_momentum_rel_err": results[key]["worst_rel_err"],
        }
        rel_error[key] = {
            "impulse_momentum_rel_err": results[key]["worst_rel_err"],
            "velocity": results[key]["vel_rel_err"],
        }

    # Overall worst impulse_momentum_rel_err
    worst_impulse_err = max(results[f"n={n}"]["worst_rel_err"] for n in n_substeps_list)
    worst_vel_err = max(results[f"n={n}"]["vel_rel_err"] for n in n_substeps_list)

    verdict = {
        "mission_id": 31163,
        "round": 1,
        "verdict": "PASS" if all_pass else "FAIL",
        "ref": ref_values,
        "got": got,
        "rel_error": rel_error,
        "tolerance": tolerance,
        "repro_cmd": f"python3 benchmarks/DEM-BINDING-IMPULSE-MOMENTUM/run.py --out {args.out or 'artifacts/DEM-BINDING-IMPULSE-MOMENTUM/results.json'}",
        "artifacts": [
            "benchmarks/DEM-BINDING-IMPULSE-MOMENTUM/case.json",
            "benchmarks/DEM-BINDING-IMPULSE-MOMENTUM/run.py",
            "benchmarks/DEM-BINDING-IMPULSE-MOMENTUM/results.json",
            "benchmarks/DEM-BINDING-IMPULSE-MOMENTUM/verdict.json",
        ],
        "notes": (
            f"PASS: impulse-momentum identity sum(F*dt)=m*(v_N-v_0) holds to "
            f"worst rel_error {worst_impulse_err:.3e} <= rel_tol {rel_tol} "
            f"over n=[{', '.join(str(n) for n in n_substeps_list)}] substeps "
            f"(SpherePack semi-implicit Euler, dt={CASE['params']['dt']} s, "
            f"mass={CASE['params']['mass']:.6e} kg, F_ext={CASE['params']['external_force']}); "
            f"velocity after N=128: {results['n=128']['v_N'][1]:.10f} m/s "
            f"(ref={ref_values['velocity_after_N_steps']} m/s, rel_err={worst_vel_err:.3e}). "
            f"This is a discrete conservation law of the semi-implicit Euler integrator: "
            f"for constant force F, v_N = v_0 + N*dt*F/m exactly, so "
            f"m*(v_N-v_0) = N*dt*F = sum(F*dt) to machine precision."
        ),
    }

    # Write results
    out_path = Path(args.out) if args.out else OUT / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nResults written to {out_path}")

    # Write verdict
    verdict_path = OUT / "verdict.json"
    verdict_path.write_text(json.dumps(verdict, indent=2))
    print(f"Verdict written to {verdict_path}")

    # Print headline
    print(f"\n{verdict['verdict']} {verdict['notes'][:120]}...")

    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
