#!/usr/bin/env python3
"""Benchmark: DEM-CLUMP-WALL-COLLISION (Angular Momentum Conservation)

Physics
-------
A rigid 2-sphere dumbbell clump (radius R, member centre separation S = 2R,
density rho) with initial spin omega_0 about +y and approach velocity v_0 at
oblique incidence angle theta to the wall normal (+z) impacts a rigid flat wall
z = 0.  The wall is an elastic-frictional (linear spring-dashpot normal,
Cundall-Strack tangential, Coulomb mu) static BoxObstacle.

Conserved quantity (reference value L_before / L_after = 1.0)
-------------------------------------------------------------
For a rigid-body impact against a fixed flat wall the wall impulse J acts at a
single contact point P on the wall plane.  The torque of J about P is zero, so
the total angular momentum about that point,

    L_P = I_world * omega + (x_cm - P) x (m * v_cm),

is invariant across the impact (Meriam & Kraige, Engineering Mechanics:
Dynamics, 8th ed., Ch. 6: L = r x p + I omega with a zero-torque point P).
About an arbitrary fixed point not at the contact point L is *not* conserved
(the wall exerts an external impulse), which is why the measurement point is
the wall contact point P, not the origin or the projection of the COM.

Configuration (single-point oblique impact, gravity-free)
---------------------------------------------------------
* Wall at z = 0 (box occupies z <= 0), normal +z.
* The dumbbell axis lies in the incidence (x,z) plane, inclined TILT = 45 deg
  to the wall plane with the lower member on the +x side, so exactly ONE member
  is in contact during the impact at every incidence angle.  Its centre offset
  gives a non-zero normal-force lever arm (normal torque about the COM), so the
  test exercises both the normal and the frictional rotational coupling.
  (A dumbbell lying parallel to the wall would contact with both members and a
  single contact point P would not exist; a vertical dumbbell has zero normal
  lever arm.)
* t = 0 is the instant of first contact: the lower sphere is just touching the
  wall (gap = 0) in the initial orientation, so the impact geometry is exactly
  the initial geometry and the spin does not pre-tumble the clump in flight.
* gravity = 0 (the benchmark physics has no body force; gravity would add a
  torque about P and is not part of the case specification).
* The clump uses the exact union inertia/mass of the touching spheres
  (``tensordem.clump.Clump``, analytic for a touching dumbbell).

Engine
------
Shipped production solver ``tensordem.particle.clump_dem.ClumpDEM`` with
``tensordem.contact.clump_contact.BoxObstacle`` / ``ContactParams`` (same
package as pyproject ``package-dir = src`` and the rest of the test suite).

Usage
-----
    PYTHONPATH=src python benchmarks/DEM-CLUMP-WALL-COLLISION/run.py \
        --angles 0 30 45 60 --out artifacts/DEM-CLUMP-WALL-COLLISION/results.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

BENCHMARK_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCHMARK_DIR.parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402

from tensordem.clump import (  # noqa: E402
    Clump,
    SphereMember as ClumpMember,
    double_sphere_inertia_analytic,
    double_sphere_mass_analytic,
)
from tensordem.contact.clump_contact import BoxObstacle, ContactParams  # noqa: E402
from tensordem.particle.clump import quat_to_matrix  # noqa: E402
from tensordem.particle.clump_dem import ClumpDEM  # noqa: E402

#: Tilt of the dumbbell axis from the wall plane (single-point contact, nonzero
#: normal lever arm; see module docstring).
TILT_DEG = 45.0
#: Time step of the production run [s].  Contact duration is ~3.5e-5 s, so
#: dt = 1e-6 s resolves the contact with ~35 steps; the dt sweep confirms the
#: conserved quantity is insensitive to dt.
DEFAULT_DT = 1.0e-6


class _EngineClump:
    """Adapter exposing the ``ClumpDEM`` particle protocol on an exact Clump.

    ``tensordem.particle.clump_dem.ClumpDEM`` reads ``local_centers``,
    ``radii``, ``mass``, ``density``, ``inertia`` and ``n_members``.
    ``tensordem.clump.Clump`` provides the machine-precision exact union mass
    properties of the touching-sphere dumbbell; this adapter maps ``inertia``
    to ``inertia_about_com`` without touching the solver.
    """

    def __init__(self, clump: Clump) -> None:
        self._clump = clump

    @property
    def local_centers(self) -> np.ndarray:
        return self._clump.local_centers

    @property
    def radii(self) -> np.ndarray:
        return self._clump.radii

    @property
    def mass(self) -> float:
        return self._clump.mass

    @property
    def density(self) -> float:
        return self._clump.density

    @property
    def inertia(self) -> np.ndarray:
        return self._clump.inertia_about_com

    @property
    def n_members(self) -> int:
        return len(self._clump)

    @property
    def name(self) -> str:
        return self._clump.name


def build_clump(params: dict):
    """Build the tilted 2-sphere dumbbell and its geometry.

    Returns ``(clump, z_cm, contact_point, axis_dir)`` where ``z_cm`` is the
    centre-of-mass height with the lower sphere just touching the wall at z=0
    and ``contact_point`` is the wall contact point P = (x_lower, y_lower, 0).
    """
    R = params["sphere_radius_mm"] / 1000.0
    S = params["sphere_separation_mm"] / 1000.0
    d0 = S / 2.0
    rho = params["density_kg_m3"]
    tilt = math.radians(TILT_DEG)
    # Axis unit vector in the (x, z) plane; +d side is the lower member (+x).
    axis = np.array([math.cos(tilt), 0.0, -math.sin(tilt)])
    d = d0 * axis
    exact = Clump(
        (ClumpMember(d.copy(), R), ClumpMember(-d.copy(), R)),
        density=rho,
        name="dumbbell-2s",
    )
    clump = _EngineClump(exact)
    z_cm = R + abs(d[2])
    P = np.array([d[0], d[1], 0.0])
    return clump, z_cm, P, axis


def geometry_validation(params: dict) -> dict:
    """Cross-check exact union mass/inertia against closed-form dumbbell values."""
    clump, _, _, _ = build_clump(params)
    R = params["sphere_radius_mm"] / 1000.0
    S = params["sphere_separation_mm"] / 1000.0
    rho = params["density_kg_m3"]
    m_ref = double_sphere_mass_analytic(R, S, rho)
    I_ref_axis = np.asarray(double_sphere_inertia_analytic(R, S, rho), dtype=float)
    # double_sphere_inertia_analytic is expressed for a dumbbell along x; the
    # benchmark dumbbell axis lies in the xz plane, so compare principal
    # moments (rotation-invariant) and the rotated tensor elementwise.
    tilt = math.radians(TILT_DEG)
    axis = np.array([math.cos(tilt), 0.0, -math.sin(tilt)])
    ex = np.array([1.0, 0.0, 0.0])
    v = np.cross(ex, axis)
    s_norm = float(np.linalg.norm(v))
    # rotation taking body-x to the dumbbell axis (Rodrigues)
    if s_norm < 1e-12:
        rot = np.eye(3)
    else:
        k = v / s_norm
        c_ang = float(np.dot(ex, axis))
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        rot = np.eye(3) + s_norm * K + (1.0 - c_ang) * (K @ K)
    I_ref = rot @ I_ref_axis @ rot.T
    m_err = abs(clump.mass - m_ref) / m_ref
    I_err = float(np.max(np.abs(clump.inertia - I_ref)) / np.max(np.abs(I_ref)))
    return {
        "mass_kg": clump.mass,
        "mass_ref_kg": m_ref,
        "mass_rel_error": float(m_err),
        "inertia_kg_m2": clump.inertia.tolist(),
        "inertia_ref_rotated_kg_m2": I_ref.tolist(),
        "inertia_principal_moments": sorted(np.linalg.eigvalsh(clump.inertia).tolist()),
        "inertia_rel_error": I_err,
    }


def angular_momentum(clump, pos, vel, quat, omega_world, P) -> np.ndarray:
    """Total angular momentum of the rigid clump about the fixed point P.

    L_P = R I_body R^T omega_world + (x_cm - P) x (m v_cm).
    """
    rotation = quat_to_matrix(quat)
    inertia_world = rotation @ clump.inertia @ rotation.T
    return inertia_world @ omega_world + np.cross(pos - P, clump.mass * vel)


def run_collision(
    theta_deg: float,
    params: dict,
    *,
    dt: float = DEFAULT_DT,
    coast_steps: int = 5,
    max_steps: int = 2000,
) -> dict:
    """Run one oblique clump-wall impact and return the conservation metrics."""
    clump, z_cm, P, _ = build_clump(params)
    R = params["sphere_radius_mm"] / 1000.0
    v0 = params["v_impact_m_s"]
    omega0 = params["omega_0_rad_s"]
    kn = params["kn_N_m"]
    kt_ratio = params["kt_ratio"]
    zeta = params["zeta"]
    mu = params["mu"]

    wall = BoxObstacle(
        center=np.array([0.0, 0.0, -0.5]),
        half=np.array([1.0, 1.0, 0.5]),
        mu=mu,
    )
    contact_params = ContactParams(
        kn=kn, kt_ratio=kt_ratio, zeta=zeta, mu=mu, mu_roll=0.0
    )

    theta = math.radians(theta_deg)
    pos0 = np.array([0.0, 0.0, z_cm])
    vel0 = np.array([-v0 * math.sin(theta), 0.0, -v0 * math.cos(theta)])
    quat0 = np.array([1.0, 0.0, 0.0, 0.0])
    omega0_world = np.array([0.0, omega0, 0.0])

    sim = ClumpDEM(
        [clump],
        positions=pos0.reshape(1, 3),
        quaternions=quat0.reshape(1, 4),
        obstacles=[wall],
        gravity=(0.0, 0.0, 0.0),
        params=contact_params,
        dt=dt,
    )
    sim.vel[0] = vel0
    sim.omega[0] = omega0_world

    # P (from build_clump) is the geometric wall contact point of the
    # touching sphere in the initial orientation; it is kept fixed in the world
    # frame for the whole measurement.  The actual first-contact point is
    # recorded as a diagnostic (it converges to P as dt -> 0).
    P_first = None

    was_contact = False
    contact_steps = 0
    max_contacts_per_step = 0
    max_penetration = 0.0
    max_point_drift = 0.0
    impulse = np.zeros(3)
    torque_impulse = np.zeros(3)
    contact_end_step = None
    force_history = []
    times = []
    history = []

    def _record(fn_val: float, ft_val: float) -> None:
        rotation = quat_to_matrix(sim.quat[0])
        omega_w = rotation @ sim.omega[0]
        L_now = angular_momentum(clump, sim.pos[0], sim.vel[0], sim.quat[0], omega_w, P)
        history.append(
            [
                float(sim.time),
                float(L_now[0]),
                float(L_now[1]),
                float(L_now[2]),
                float(np.linalg.norm(L_now)),
                float(sim.vel[0, 0]),
                float(sim.vel[0, 2]),
                float(omega_w[1]),
                float(fn_val),
                float(ft_val),
            ]
        )

    for step in range(max_steps):
        contacts = sim.step()
        n_contacts = len(contacts["fn"])
        if n_contacts > 0:
            if P_first is None:
                P_first = np.array(contacts["point"][0], dtype=float, copy=True)
                P_first[2] = 0.0
            was_contact = True
            contact_steps += 1
            max_contacts_per_step = max(max_contacts_per_step, n_contacts)
            max_penetration = max(max_penetration, float(contacts["penetration"].max()))
            # Force on the clump: +fn * z - normal_in*... (normal stored is
            # particle->wall), see tensordem.particle.clump_dem wall branch.
            force = -contacts["fn"][:, None] * contacts["normal"] + contacts["ft"]
            f_total = force.sum(axis=0)
            point = contacts["point"][0]
            max_point_drift = max(max_point_drift, float(np.linalg.norm(point - P)))
            impulse += f_total * sim.dt
            torque_impulse += np.cross(point - P, f_total) * sim.dt
            force_history.append([float(f_total[0]), float(f_total[2])])
            times.append(sim.time)
        if n_contacts > 0:
            _record(float(contacts["fn"][0]), float(contacts["ft"][0][0]))
        else:
            _record(0.0, 0.0)
        if was_contact and n_contacts == 0:
            contact_end_step = step
            break

    collision_over = contact_end_step is not None
    for _ in range(coast_steps):
        sim.step()
        _record(0.0, 0.0)

    L_init = angular_momentum(clump, pos0, vel0, quat0, omega0_world, P)
    omega_f_world = quat_to_matrix(sim.quat[0]) @ sim.omega[0]
    L_final = angular_momentum(
        clump, sim.pos[0], sim.vel[0], sim.quat[0], omega_f_world, P
    )

    L_init_norm = float(np.linalg.norm(L_init))
    L_final_norm = float(np.linalg.norm(L_final))
    ratio = float(L_init_norm / L_final_norm) if L_final_norm > 0.0 else float("nan")
    rel_error = float(abs(L_final_norm - L_init_norm) / L_init_norm)

    # Discrete angular impulse-momentum identity vs the integrated contact
    # torque about the fixed point P: dL_P = sum_k (x_c,k - P) x F_k dt.
    dL = L_final - L_init
    identity_residual = float(
        np.linalg.norm(dL - torque_impulse) / max(L_init_norm, 1e-30)
    )

    # Contact-point normal relative velocity before/after (effective restitution)
    arm = P - pos0
    v_point_init = vel0 + np.cross(omega0_world, arm)
    v_point_final = sim.vel[0] + np.cross(omega_f_world, P - sim.pos[0])
    e_measured = float(-v_point_final[2] / v_point_init[2])

    # Analytic rigid-body impulse-momentum map for the measured contact impulse
    # J = int F dt acting at the contact point P (arm r0 = P - x_cm(0)):
    #   v_f = v_i + J/m ;  omega_f = omega_i + I_world^-1 (r0 x J).
    rotation0 = quat_to_matrix(quat0)
    inertia_world0 = rotation0 @ clump.inertia @ rotation0.T
    r0 = P - pos0
    v_analytic = vel0 + impulse / clump.mass
    omega_analytic = omega0_world + np.linalg.solve(inertia_world0, np.cross(r0, impulse))
    v_map_error = float(
        np.linalg.norm(sim.vel[0] - v_analytic) / max(np.linalg.norm(sim.vel[0]), 1e-30)
    )
    omega_map_error = float(
        np.linalg.norm(omega_f_world - omega_analytic)
        / max(np.linalg.norm(omega_f_world), 1e-30)
    )

    return {
        "theta_deg": float(theta_deg),
        "L_init_norm": L_init_norm,
        "L_final_norm": L_final_norm,
        "ratio": ratio,
        "rel_error": rel_error,
        "collision_over": bool(collision_over),
        "contact_steps": contact_steps,
        "max_contacts_per_step": max_contacts_per_step,
        "max_penetration_m": max_penetration,
        "max_contact_point_drift_m": max_point_drift,
        "torque_impulse_identity_residual": identity_residual,
        "restitution_measured": e_measured,
        "L_init_vec": L_init.tolist(),
        "L_final_vec": L_final.tolist(),
        "v_init": vel0.tolist(),
        "v_final": sim.vel[0].tolist(),
        "omega_init_world": omega0_world.tolist(),
        "omega_final_world": omega_f_world.tolist(),
        "contact_point_P": P.tolist(),
        "first_contact_point": P_first.tolist() if P_first is not None else None,
        "contact_impulse": impulse.tolist(),
        "analytic_v_final": v_analytic.tolist(),
        "analytic_omega_final_world": omega_analytic.tolist(),
        "analytic_v_map_rel_error": v_map_error,
        "analytic_omega_map_rel_error": omega_map_error,
        "dt": float(dt),
        "steps": contact_end_step if contact_end_step is not None else max_steps,
        "force_history": force_history,
        "force_times": times,
        "history_columns": [
            "time", "Lx", "Ly", "Lz", "Lnorm", "vx", "vz", "omega_y", "fn", "ft_x",
        ],
        "history": history,
    }


def _resolve_out(path_str: str) -> Path:
    path = Path(path_str)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--angles", nargs="+", type=float, default=[0, 30, 45, 60])
    parser.add_argument(
        "--out",
        type=str,
        default="artifacts/DEM-CLUMP-WALL-COLLISION/results.json",
    )
    parser.add_argument(
        "--dt", type=float, default=DEFAULT_DT, help="time step [s]"
    )
    parser.add_argument(
        "--sensitivity-out",
        type=str,
        default="",
        help="optional path for the dt-sweep / tilt sensitivity JSON",
    )
    parser.add_argument(
        "--geometry-out",
        type=str,
        default="",
        help="optional path for the geometry validation JSON",
    )
    args = parser.parse_args()

    case_path = BENCHMARK_DIR / "case.json"
    with open(case_path, "r", encoding="utf-8") as fh:
        case = json.load(fh)
    params = case["params"]
    tol = float(case["tolerance"]["rel_tol"])

    geom = geometry_validation(params)
    print(
        "Geometry: mass={:.6e} kg (rel err {:.2e}), inertia rel err {:.2e}".format(
            geom["mass_kg"], geom["mass_rel_error"], geom["inertia_rel_error"]
        )
    )
    if args.geometry_out:
        gpath = _resolve_out(args.geometry_out)
        gpath.parent.mkdir(parents=True, exist_ok=True)
        with open(gpath, "w", encoding="utf-8") as fh:
            json.dump(geom, fh, indent=2)

    t0 = time.perf_counter()
    results = []
    for theta in args.angles:
        res = run_collision(float(theta), params, dt=args.dt)
        results.append(res)
        print(
            "theta={:5.1f} deg | L_init={:.6e} L_final={:.6e} "
            "ratio={:.6f} rel_error={:.6e} contacts={}/step={} steps={}".format(
                res["theta_deg"],
                res["L_init_norm"],
                res["L_final_norm"],
                res["ratio"],
                res["rel_error"],
                res["contact_steps"],
                res["max_contacts_per_step"],
                res["steps"],
            )
        )
    elapsed = time.perf_counter() - t0

    # Trim the heavy per-step histories from the saved results.
    out_results = []
    for res in results:
        record = {k: v for k, v in res.items() if not k.startswith("_")}
        record.pop("force_history", None)
        record.pop("force_times", None)
        record.pop("history", None)
        record.pop("history_columns", None)
        out_results.append(record)

    out_path = _resolve_out(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out_results, fh, indent=2)

    if args.sensitivity_out:
        sens = {"dt_sweep": [], "gap_sweep": []}
        for dt in [2e-6, 1e-6, 5e-7, 2.5e-7]:
            row = run_collision(45.0, params, dt=dt, max_steps=int(2e-3 / dt))
            sens["dt_sweep"].append(
                {
                    "dt": dt,
                    "rel_error": row["rel_error"],
                    "ratio": row["ratio"],
                    "omega_final_y": row["omega_final_world"][1],
                    "v_final_z": row["v_final"][2],
                    "contact_steps": row["contact_steps"],
                }
            )
        # Initial-gap sensitivity: launch from a small free-flight gap with the
        # same orientation and velocity (spin pre-rotates slightly before impact).
        for gap in [0.0, 1e-5, 1e-4]:
            row = run_collision_with_gap(theta_deg=45.0, params=params, gap=gap)
            sens["gap_sweep"].append(row)
        spath = _resolve_out(args.sensitivity_out)
        spath.parent.mkdir(parents=True, exist_ok=True)
        with open(spath, "w", encoding="utf-8") as fh:
            json.dump(sens, fh, indent=2)

    all_pass = all(r["rel_error"] <= tol for r in results)
    print(f"Elapsed {elapsed:.2f} s; results saved to {out_path}")
    print("VERDICT: PASS" if all_pass else "VERDICT: FAIL")
    if not all_pass:
        for r in results:
            if r["rel_error"] > tol:
                print(
                    f"  FAIL: theta={r['theta_deg']}, rel_error={r['rel_error']:.6e} > {tol}"
                )
    return 0 if all_pass else 1


def run_collision_with_gap(theta_deg: float, params: dict, gap: float) -> dict:
    """Sensitivity probe: same impact launched from a free-flight gap above the wall."""
    clump, z_cm, P0, _ = build_clump(params)
    R = params["sphere_radius_mm"] / 1000.0
    v0 = params["v_impact_m_s"]
    omega0 = params["omega_0_rad_s"]
    theta = math.radians(theta_deg)
    wall = BoxObstacle(
        center=np.array([0.0, 0.0, -0.5]), half=np.array([1.0, 1.0, 0.5]), mu=params["mu"]
    )
    contact_params = ContactParams(
        kn=params["kn_N_m"],
        kt_ratio=params["kt_ratio"],
        zeta=params["zeta"],
        mu=params["mu"],
        mu_roll=0.0,
    )
    pos0 = np.array([0.0, 0.0, z_cm + gap])
    vel0 = np.array([-v0 * math.sin(theta), 0.0, -v0 * math.cos(theta)])
    quat0 = np.array([1.0, 0.0, 0.0, 0.0])
    omega0_world = np.array([0.0, omega0, 0.0])
    sim = ClumpDEM(
        [clump],
        positions=pos0.reshape(1, 3),
        quaternions=quat0.reshape(1, 4),
        obstacles=[wall],
        gravity=(0.0, 0.0, 0.0),
        params=contact_params,
        dt=DEFAULT_DT,
    )
    sim.vel[0] = vel0
    sim.omega[0] = omega0_world

    was = False
    P = P0.copy()
    max_steps = int((abs(gap) / (v0 * max(math.cos(theta), 1e-6)) + 2e-3) / DEFAULT_DT)
    for _ in range(max_steps):
        contacts = sim.step()
        if len(contacts["fn"]) > 0:
            if not was:
                was = True
                P = np.array(contacts["point"][0], copy=True)
                P[2] = 0.0
            break
    if not was:
        return {"gap_m": gap, "contact": False}

    # Reconstruct the pre-impact state: restart-free measurement of L at t=0
    # (free flight conserves L about the fixed point P).
    L_init = angular_momentum(clump, pos0, vel0, quat0, omega0_world, P)
    was_contact = True
    contact_steps = 1
    for step in range(max_steps):
        contacts = sim.step()
        if len(contacts["fn"]) > 0:
            contact_steps += 1
            was_contact = True
        elif was_contact:
            break
    for _ in range(5):
        sim.step()
    omega_f_world = quat_to_matrix(sim.quat[0]) @ sim.omega[0]
    L_final = angular_momentum(clump, sim.pos[0], sim.vel[0], sim.quat[0], omega_f_world, P)
    L0 = float(np.linalg.norm(L_init))
    Lf = float(np.linalg.norm(L_final))
    return {
        "gap_m": gap,
        "contact": True,
        "contact_steps": contact_steps,
        "ratio": L0 / Lf,
        "rel_error": abs(Lf - L0) / L0,
        "contact_point_P": P.tolist(),
    }


if __name__ == "__main__":
    raise SystemExit(main())
