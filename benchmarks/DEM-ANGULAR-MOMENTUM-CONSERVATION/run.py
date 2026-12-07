#!/usr/bin/env python3
"""DEM-ANGULAR-MOMENTUM-CONSERVATION: frictionless oblique wall collision.

Physical problem
================
A single spinning sphere (radius r = 0.001 m, density 2500 kg/m^3) moves with
velocity v0 = [1.0, 0.5, 0.0] m/s and spin omega0 = [0, 0, 10] rad/s and
collides obliquely with a *frictionless* (mu = 0) plane wall.  The wall is the
half-space ``x <= 0.002`` (normal ``n = [-1, 0, 0]``); the sphere starts at
``x = 0.0009`` (its right surface 0.0001 m from the wall) and approaches in
``+x``.

Because the wall is frictionless, the contact force is purely normal
(``F = F_n n``, no tangential component) and it passes through the centre of
mass (the contact point is ``r_vec = -r n``, parallel to ``n``), so the torque
``tau = r_vec x F`` is identically zero.  The rigid-body conservation laws that
this benchmark verifies are therefore:

1. ``spin_conservation_ratio = |omega_final| / |omega_initial| = 1.0``
   -- no torque is applied, so the angular velocity is unchanged;
2. ``tangential_velocity_ratio = |v_t_final| / |v_t_initial| = 1.0``
   -- the tangential velocity component (parallel to the wall, here ``v_y``)
   is unchanged by a purely normal impulse;
3. ``normal_velocity_restitution = |v_n_final| / |v_n_initial| = 1.0``
   -- with ``restitution = 1.0`` (zero normal dashpot) the normal velocity is
   exactly reversed (a conservative bounce).

Solver
======
The benchmark drives the shipped array-native ``tensordem.sphere_pack_dem``
``SpherePack`` engine (velocity-Verlet, ``(N,3)`` state arrays).  The wall
contact law (``_wall_contacts``) evaluates the contact-point velocity
``v_contact = v + omega x r_vec`` (so the spin is seen by the tangential
branch) and applies ``F = F_n n + F_t`` with ``F_t`` from the Cundall-Strack
Mindlin spring saturated at ``mu F_n``.  With ``mu = 0`` the tangential branch
is identically zero and the torque ``r_vec x F`` vanishes -- this is exactly
the physics the benchmark checks.  No new integration kernel is written.

Usage:
    PYTHONPATH=src python benchmarks/DEM-ANGULAR-MOMENTUM-CONSERVATION/run.py \
        [--out PATH] [--fig PATH]
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from tensordem.sphere_pack_dem import SpherePack, SpherePackConfig, SphereWall
from tensordem.superquadric_kernel import ContactMaterial

# ---------------------------------------------------------------------------
# Benchmark parameters (from the machine-registered case spec)
# ---------------------------------------------------------------------------
RADIUS = 0.001          # m
DENSITY = 2500.0        # kg/m^3
E_STAR = 1.0e9          # Pa, reduced modulus (Hertz normal branch)
G_STAR = 4.0e8          # Pa, reduced shear modulus
MU = 0.0                # wall friction (frictionless)
MU_ROLLING = 0.0        # no rolling resistance
RESTITUTION = 1.0       # perfectly elastic (zero normal dashpot)
V0 = np.array([1.0, 0.5, 0.0])     # m/s, initial velocity (oblique)
W0 = np.array([0.0, 0.0, 10.0])    # rad/s, initial spin
WALL_NORMAL = np.array([-1.0, 0.0, 0.0])   # wall normal (points away from free half-space)
WALL_OFFSET = -0.002    # wall plane: n . x >= offset  ->  x <= 0.002
START_POS = np.array([0.0009, 0.0, 0.0])   # m, right surface 1e-4 m from wall
GRAVITY = np.zeros(3)   # no external body force

# Sensitivity study (report requirement: at least two points)
DT_FACTORS = [1.0, 0.5, 0.25]        # timestep refinement (dt_ref * factor)
SPIN_SWEEP = [10.0, 50.0, 100.0]     # rad/s, spin-magnitude sensitivity


def make_material() -> ContactMaterial:
    return ContactMaterial(
        e_star=E_STAR, g_star=G_STAR, mu=MU, mu_rolling=MU_ROLLING,
        restitution=RESTITUTION, normal_law="auto",
    )


def build_sphere(dt: float | None = None) -> SpherePack:
    """Single spinning sphere approaching the frictionless wall at x = 0.002."""
    mat = make_material()
    cfg = SpherePackConfig(
        material=mat, gravity=GRAVITY.copy(), integrator="velocity_verlet",
        dt=dt, spin_slip=True,
    )
    walls = [SphereWall(WALL_NORMAL.copy(), WALL_OFFSET, mu=MU, label="frictionless_wall")]
    sp = SpherePack(START_POS[None, :], np.full(1, RADIUS), DENSITY, walls, cfg)
    sp.vel[0] = V0
    sp.omega[0] = W0
    return sp


def wall_gap(sp: SpherePack) -> float:
    """Signed gap of the single particle to the wall (negative = penetrating)."""
    return float(sp.pos[0] @ sp.walls[0].normal - sp.walls[0].offset - RADIUS)


def run_collision(dt: float | None = None, *, max_steps: int = 20_000) -> dict:
    """Run one oblique collision; return the conservation metrics at separation.

    The collision is complete when the particle has (a) been in contact with the
    wall (``gap < 0`` at some step) and (b) separated (``gap > 0``) with its
    normal velocity pointing away from the wall (``v_n > 0``).  A short
    post-separation coast (``n_extra``) lets the contact spring fully unload so
    the measured state is the free-flight rebound.
    """
    sp = build_sphere(dt)
    nrm = sp.walls[0].normal
    v_n0 = float(V0 @ nrm)          # < 0: approaching the wall
    v_t0 = V0 - v_n0 * nrm          # tangential component (parallel to wall)
    w0_mag = float(np.linalg.norm(W0))

    t_start = time.perf_counter()
    steps = 0
    was_contact = False
    separated_at = None
    n_extra = 20                     # post-separation coast steps
    while steps < max_steps:
        sp.step()
        steps += 1
        gap = wall_gap(sp)
        if gap < 0.0:
            was_contact = True
        if was_contact and gap > 0.0 and float(sp.vel[0] @ nrm) > 0.0:
            if separated_at is None:
                separated_at = steps
            if steps >= separated_at + n_extra:
                break
    elapsed = time.perf_counter() - t_start

    v_f = sp.vel[0]
    w_f = sp.omega[0]
    v_n1 = float(v_f @ nrm)
    v_t1 = v_f - v_n1 * nrm
    return {
        "dt_s": float(sp.dt),
        "steps": steps,
        "separated_at_step": separated_at,
        "wall_time_s": elapsed,
        "spin_conservation_ratio": float(np.linalg.norm(w_f) / w0_mag),
        "tangential_velocity_ratio": float(np.linalg.norm(v_t1) / np.linalg.norm(v_t0)),
        "normal_velocity_restitution": float(abs(v_n1) / abs(v_n0)),
        "spin_error_abs_rad_s": float(np.linalg.norm(w_f - W0)),
        "tangential_velocity_error_abs_m_s": float(np.linalg.norm(v_t1 - v_t0)),
        "normal_velocity_error_abs_m_s": float(abs(v_n1) - abs(v_n0)),
        "final_velocity_m_s": [float(x) for x in v_f],
        "final_spin_rad_s": [float(x) for x in w_f],
        "final_position_m": [float(x) for x in sp.pos[0]],
        "final_gap_m": wall_gap(sp),
        "max_penetration_ratio": float(sp.max_penetration_ratio),
    }


def run_trajectory(dt: float | None = None, *, n_steps: int = 400) -> dict:
    """Record the full trajectory (pos/vel/spin vs step) for the figure."""
    sp = build_sphere(dt)
    nrm = sp.walls[0].normal
    xs, ys, vxs, vys, wzs, gaps = [], [], [], [], [], []
    for _ in range(n_steps):
        sp.step()
        xs.append(float(sp.pos[0, 0]))
        ys.append(float(sp.pos[0, 1]))
        vxs.append(float(sp.vel[0, 0]))
        vys.append(float(sp.vel[0, 1]))
        wzs.append(float(sp.omega[0, 2]))
        gaps.append(wall_gap(sp))
    return {
        "x_m": xs, "y_m": ys, "vx_m_s": vxs, "vy_m_s": vys,
        "omega_z_rad_s": wzs, "gap_m": gaps,
        "dt_s": float(sp.dt), "n_steps": n_steps,
    }


def main() -> dict:
    # Primary case (benchmark spec: default dt from estimate_dt).
    primary = run_collision()

    # Sensitivity: timestep refinement (dt_ref * factor).
    dt_ref = primary["dt_s"]
    dt_sweep = [run_collision(dt_ref * f) for f in DT_FACTORS]

    # Sensitivity: spin magnitude (same geometry, different initial spin).
    spin_sweep = []
    for w_mag in SPIN_SWEEP:
        sp = build_sphere()
        sp.omega[0] = np.array([0.0, 0.0, w_mag])
        nrm = sp.walls[0].normal
        v_n0 = float(V0 @ nrm)
        v_t0 = V0 - v_n0 * nrm
        w0_mag = float(w_mag)
        steps = 0
        was_contact = False
        while steps < 20_000:
            sp.step()
            steps += 1
            gap = wall_gap(sp)
            if gap < 0.0:
                was_contact = True
            if was_contact and gap > 0.0 and float(sp.vel[0] @ nrm) > 0.0:
                break
        v_f = sp.vel[0]
        w_f = sp.omega[0]
        v_n1 = float(v_f @ nrm)
        v_t1 = v_f - v_n1 * nrm
        spin_sweep.append({
            "initial_spin_rad_s": w_mag,
            "steps": steps,
            "spin_conservation_ratio": float(np.linalg.norm(w_f) / w0_mag),
            "tangential_velocity_ratio": float(np.linalg.norm(v_t1) / np.linalg.norm(v_t0)),
            "normal_velocity_restitution": float(abs(v_n1) / abs(v_n0)),
            "final_spin_rad_s": [float(x) for x in w_f],
        })

    # Full trajectory for the figure (primary dt).
    trajectory = run_trajectory()

    return {
        "case": "DEM-ANGULAR-MOMENTUM-CONSERVATION",
        "params": {
            "radius_m": RADIUS, "density_kg_m3": DENSITY,
            "restitution": RESTITUTION, "wall_friction_mu": MU,
            "initial_velocity_m_s": [float(x) for x in V0],
            "initial_spin_rad_s": [float(x) for x in W0],
            "e_star_Pa": E_STAR, "g_star_Pa": G_STAR,
            "wall_normal": [float(x) for x in WALL_NORMAL],
            "wall_offset_m": WALL_OFFSET,
            "initial_position_m": [float(x) for x in START_POS],
            "gravity_m_s2": [float(x) for x in GRAVITY],
        },
        "primary": primary,
        "sensitivity_dt_sweep": dt_sweep,
        "sensitivity_spin_sweep": spin_sweep,
        "trajectory": trajectory,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None, help="output JSON path")
    ap.add_argument("--fig", default=None, help="figure PNG path")
    args = ap.parse_args()
    result = main()

    if args.fig:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa: E402
        traj = result["trajectory"]
        fig, axes = plt.subplots(2, 2, figsize=(10, 8))
        t = np.arange(len(traj["x_m"])) * traj["dt_s"]
        # (a) trajectory in the x-y plane
        axes[0, 0].plot(traj["x_m"], traj["y_m"], "o-", ms=2, lw=1)
        axes[0, 0].axvline(0.001, color="r", ls="--", lw=1,
                           label="wall contact plane (x = r)")
        axes[0, 0].set(xlabel="x [m]", ylabel="y [m]", title="Trajectory (oblique)")
        axes[0, 0].legend()
        # (b) velocity components vs time
        axes[0, 1].plot(t, traj["vx_m_s"], label="v_x (normal)")
        axes[0, 1].plot(t, traj["vy_m_s"], label="v_y (tangential)")
        axes[0, 1].axhline(0.5, color="k", ls=":", lw=1, label="v_y initial")
        axes[0, 1].set(xlabel="t [s]", ylabel="v [m/s]", title="Velocity components")
        axes[0, 1].legend()
        # (c) spin vs time
        axes[1, 0].plot(t, traj["omega_z_rad_s"], label="omega_z")
        axes[1, 0].axhline(10.0, color="k", ls=":", lw=1, label="omega_z initial")
        axes[1, 0].set(xlabel="t [s]", ylabel="omega [rad/s]", title="Spin (conserved)")
        axes[1, 0].legend()
        # (d) wall gap vs time
        axes[1, 1].plot(t, traj["gap_m"], label="gap")
        axes[1, 1].axhline(0.0, color="r", ls="--", lw=1, label="contact")
        axes[1, 1].set(xlabel="t [s]", ylabel="gap [m]", title="Wall gap")
        axes[1, 1].legend()
        fig.tight_layout()
        fig_path = pathlib.Path(args.fig)
        fig_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_path, dpi=150)
        print(f"wrote {fig_path}")

    if args.out:
        out = pathlib.Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        # drop the trajectory from the JSON artifact (kept for the figure only)
        payload = {k: v for k, v in result.items() if k != "trajectory"}
        out.write_text(json.dumps(payload, indent=2))
        print(f"wrote {out}")
    else:
        print(json.dumps({k: v for k, v in result.items() if k != "trajectory"},
                         indent=2))
