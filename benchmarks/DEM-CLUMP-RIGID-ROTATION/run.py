#!/usr/bin/env python3
"""DEM-CLUMP-RIGID-ROTATION: rigid 2-sphere dumbbell under constant torque.

Physical problem
================
A rigid 2-sphere clump (dumbbell, spheres touching, centres separated by
2R) in free space is subjected to a constant external torque
``tau = [0, 0, 1e-10] N.m`` about the transverse principal axis (z) through
the union centre of mass.  Rigid-body mechanics (Newton's second law for
rotation) requires

    alpha = tau / I

with I the *analytic union* moment of inertia about that axis.  For a
touching dumbbell (R = 1e-3 m, rho = 2500 kg/m^3):

    m = (4/3) pi R^3 rho
    I = 2 * [(2/5) m R^2 + m R^2] = (14/5) m R^2 = (56/15) pi rho R^5
      = 2.932153143e-11 kg.m^2
    alpha = tau / I = 3.410473 rad/s^2   (spec ref 3.41, rounded)

Solver
======
``tensordem.clump_dynamics.ClumpBody`` (velocity-Verlet translation +
body-frame quaternion/Euler rotation).  The inertia tensor driving the
integrator is the analytic union inclusion-exclusion result of
``tensordem.clump_inertia.union_mass_properties`` (closed form, exact for a
touching dumbbell -- the pair lens has zero volume), *not* a voxel estimate.
The shipped integrator applies gravity + contact forces only, so the constant
external torque is injected by a minimal ``net_force`` override
(``TorqueClumpBody`` below); gravity = 0 and there are no contacts.

Measured quantity
================
``alpha`` from the slope of ``omega_z(t)`` (linear least-squares fit over the
recorded history).  For a constant torque about a principal axis with the
body starting from rest, ``omega(t) = alpha t`` is exactly linear, so the fit
recovers alpha to integrator precision.  Secondary exact balances recorded:
rotation angle ``theta(t) = 0.5 alpha t^2`` (from the quaternion), work-energy
``E = tau * theta``, angular momentum ``L_z = tau * t``, and zero
translation.

Usage
=====
    PYTHONPATH=src python benchmarks/DEM-CLUMP-RIGID-ROTATION/run.py \
        --out artifacts/DEM-CLUMP-RIGID-ROTATION/results.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensordem.clump import Clump, SphereMember  # noqa: E402
from tensordem.clump_dynamics import ClumpBody  # noqa: E402
from tensordem.clump_inertia import union_mass_properties  # noqa: E402


class TorqueClumpBody(ClumpBody):
    """ClumpBody with an added constant external torque (world frame).

    The shipped integrator applies gravity + contact forces only.  For
    rotation about a principal axis the world-frame torque vector is
    invariant under the body rotation, so the body-frame torque is constant
    as well and the problem stays 1-DOF.
    """

    def __init__(self, *args, external_torque=(0.0, 0.0, 0.0), **kwargs):
        super().__init__(*args, **kwargs)
        self.external_torque = np.asarray(external_torque, dtype=np.float64)

    def net_force(self, contacts, *, dt, commit=False):
        force, torque = super().net_force(contacts, dt=dt, commit=commit)
        return force, torque + self.external_torque


def run_one(dt: float, duration: float, clump: Clump, I_analytic: np.ndarray,
            tau: np.ndarray) -> dict:
    body = TorqueClumpBody(
        clump,
        position=(0.0, 0.0, 0.0),
        velocity=(0.0, 0.0, 0.0),
        angular_velocity=(0.0, 0.0, 0.0),
        gravity=(0.0, 0.0, 0.0),
        external_torque=tau,
    )
    # spec: the integrator is driven by the analytic union inertia
    body.inertia_body = I_analytic.copy()
    body.inverse_inertia_body = np.linalg.inv(body.inertia_body)

    n_steps = int(round(duration / dt))
    hist = body.run(n_steps, dt)
    t = hist["time"]
    omega = hist["omega_body"]

    alpha_fit = float(np.polyfit(t, omega[:, 2], 1)[0])

    # rotation angle from the quaternion (w, x, y, z)
    w = np.clip(np.abs(hist["quaternion"][:, 0]), 0.0, 1.0)
    theta = 2.0 * np.arccos(w)
    theta_exact = 0.5 * alpha_fit * t**2
    theta_err = float(np.max(np.abs(theta - theta_exact)))

    # work-energy and angular-momentum balances at t_end
    E = float(body.kinetic_energy())
    W = float(tau[2]) * float(theta[-1])
    Lz = float(body.angular_momentum_world()[2])
    Lz_exact = float(tau[2] * float(t[-1]))

    return {
        "dt": dt,
        "n_steps": n_steps,
        "alpha_fit": alpha_fit,
        "theta_max_abs_err": theta_err,
        "energy_work_rel_err": abs(E - W) / W,
        "Lz_rel_err": abs(Lz - Lz_exact) / Lz_exact,
        "max_translation": float(np.max(np.abs(hist["position"]))),
        "max_omega_xy": float(np.max(np.abs(omega[:, :2]))),
        "omega_z_end": float(omega[-1, 2]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Rigid clump constant-torque rotation benchmark")
    parser.add_argument("--case", default=str(HERE / "case.json"))
    parser.add_argument("--out", default=str(
        REPO / "artifacts" / "DEM-CLUMP-RIGID-ROTATION" / "results.json"))
    args = parser.parse_args()

    case = json.loads(Path(args.case).read_text())
    p = case["params"]
    R = float(p["sphere_radius"])
    rho = float(p["sphere_density"])
    tau = np.asarray(p["torque"], dtype=float)
    duration = float(p["duration_s"])
    ref_value = float(case["ref"][0]["value"])
    rel_tol = float(case["tolerance"]["rel_tol"])

    # --- geometry: touching 2-sphere dumbbell along x, COM at origin ---
    centers = [(-R, 0.0, 0.0), (R, 0.0, 0.0)]
    radii = [R, R]

    # --- analytic union inertia (spec reference implementation) ---
    analytic = union_mass_properties(centers, radii, rho)
    I_analytic = np.asarray(analytic["inertia"], dtype=float)

    # --- independent closed-form dumbbell inertia ---
    m = (4.0 / 3.0) * math.pi * R**3 * rho
    I_closed = (14.0 / 5.0) * m * R**2
    alpha_closed = float(tau[2]) / I_closed

    # --- production clump (closed-form union inertia, tensordem.clump) ---
    clump = Clump([SphereMember(c, R) for c in centers], density=rho,
                  inertia_model="union")
    I_prod = np.asarray(clump.inertia_about_com, dtype=float)
    inertia_crosscheck = float(np.max(np.abs(I_analytic - I_prod)) / I_closed)

    # --- dt sweep (convergence / sensitivity) ---
    dts = [1e-2, 5e-3, 1e-3, 5e-4, 1e-4]
    sweep = [run_one(dt, duration, clump, I_analytic, tau) for dt in dts]
    primary = sweep[-1]  # finest dt

    alpha_got = primary["alpha_fit"]
    rel_error_ref = abs(alpha_got - ref_value) / abs(ref_value)
    verdict = "PASS" if rel_error_ref <= rel_tol else "FAIL"

    def _py(o):
        if isinstance(o, dict):
            return {k: _py(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_py(v) for v in o]
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, (np.bool_, bool, int, float, str, type(None))):
            return o
        return str(o)

    results = {
        "case": case["code"],
        "title": case["title"],
        "params": {
            "clump": p["clump"],
            "walls": p["walls"],
            "sphere_radius_m": R,
            "sphere_density_kg_m3": rho,
            "sphere_center_separation_m": float(p["sphere_center_separation"]),
            "torque_Nm": tau.tolist(),
            "gravity": p["gravity"],
            "duration_s": duration,
        },
        "inertia": {
            "mass_kg": m,
            "closed_form_transverse_kg_m2": I_closed,
            "analytic_union_kg_m2": I_analytic.tolist(),
            "production_clump_union_kg_m2": I_prod.tolist(),
            "analytic_vs_production_max_rel_diff": inertia_crosscheck,
            "union_mass_properties_flags": {
                k: v for k, v in analytic.items() if k != "inertia"
            },
        },
        "alpha": {
            "closed_form_rad_s2": alpha_closed,
            "measured_rad_s2": alpha_got,
            "ref_rad_s2": ref_value,
            "rel_error_vs_ref": rel_error_ref,
            "rel_error_vs_closed_form": abs(alpha_got - alpha_closed) / alpha_closed,
        },
        "dt_sweep": sweep,
        "tolerance": case["tolerance"],
        "verdict": verdict,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_py(results), indent=2))
    print(json.dumps({
        "verdict": verdict,
        "alpha_got_rad_s2": alpha_got,
        "alpha_ref_rad_s2": ref_value,
        "alpha_closed_form_rad_s2": alpha_closed,
        "rel_error_vs_ref": rel_error_ref,
        "out": str(out),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
