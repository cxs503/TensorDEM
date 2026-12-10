#!/usr/bin/env python3
"""DEM-VIRIAL-PRESSURE-IDENTITY: contact-virial pressure vs wall momentum-flux pressure.

Physical problem
================
In a consolidated granular packing the pressure computed from the contact
virial,

    P_vir  = (1/dV) * sum_{i<j} F_ij . r_ij          (d = 3)

must (per the benchmark spec) equal the pressure calculated from the wall
momentum flux,

    P_wall = (1/A) * sum_{wall} F_wall . n_wall .

Any mismatch is flagged as a force-balance / bookkeeping defect.

R2 reference correction (m31154)
--------------------------------
The two-term identity ``P_vir = P_wall`` is **not** a valid consequence of the
virial theorem for a *body-force-loaded* (gravity) packing: the contact virial
C = sum_{i<j} F_ij.r_ij excludes the wall contacts that carry the weight, so
the two pressures differ by the hydrostatic (gravity) contribution.  The
correct static identity is the **full** virial (Clausius / standard DEM
literature; the repo's own ``granular2d.stress.stress_balance`` implements the
same form with ``W_ext = boundary + body``):

    C + W + G = 0,

with C = contact virial, W = sum_{i,w} F_iw.r_i (wall virial, weighted by
particle position) and G = sum_i m_i g.r_i (gravity virial).  ``stress_balance``
docstring: ``boundary_traction_rel`` (the two-term identity) *equals*
``virial_identity_static_rel`` (the full virial) *when gravity/drag are zero* --
i.e. the two-term identity is the gravity-free special case, not the general
statement.

This driver therefore reports BOTH quantities:

* ``benchmark``  -- the as-registered two-term identity (kept for transparency;
  it is expected to FAIL under gravity by the hydrostatic contribution);
* ``corrected_benchmark`` -- the full virial balance ``|C + W + G| / scale``
  (the physically-correct statement), which is the basis of the R2 verdict.

Usage:
    PYTHONPATH=src python benchmarks/DEM-VIRIAL-PRESSURE-IDENTITY/run.py
    PYTHONPATH=src python benchmarks/DEM-VIRIAL-PRESSURE-IDENTITY/run.py --out PATH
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

from tensordem.sphere_pack_dem import (
    SpherePack,
    SpherePackConfig,
    SphereWall,
)
from tensordem.superquadric_kernel import ContactMaterial

# ---------------------------------------------------------------------------
# Benchmark parameters (from the machine-registered case spec)
# ---------------------------------------------------------------------------
L = 0.10                 # m, box side (cubic)
RADIUS = 0.001           # m, particle radius
DENSITY = 2500.0         # kg/m^3
GRAVITY = np.array([0.0, 0.0, -9.81])
N_PARTICLES = 1000
CONSOLIDATION_STEPS = 5000
MEASURE_WINDOW = 1000    # last 1000 steps
REL_TOL = 0.05           # benchmark tolerance on |P_vir - P_wall| / P_wall

# Contact material (Hertz + dashpot).  The modulus / friction values are not
# part of the registered spec; they only set the consolidation dynamics and do
# not enter the virial identity (which is a force-balance statement).
E_STAR = 1.0e7           # Pa, effective normal modulus (soft: gentle consolidation)
MU = 0.4                # Coulomb friction
RESTITUTION = 0.05       # low -> strongly damped, quasi-static consolidation
MU_ROLLING = 0.05

V_BOX = L ** 3          # m^3
A_BOX = 6.0 * L ** 2    # m^2, total area of the 6 walls


def build_walls():
    """Six rigid walls of the cubic box; normals point into the free region."""
    # Convention (SphereWall): the free half-space is ``normal . x >= offset``
    # and the wall pushes particles into that half-space.  For the three
    # "upper" walls the inward normal is -axis, so the offset is -L (NOT +L):
    # e.g. top wall free region is -z >= -L  <=>  z <= L.
    return [
        SphereWall(normal=[1.0, 0.0, 0.0], offset=0.0),
        SphereWall(normal=[-1.0, 0.0, 0.0], offset=-L),
        SphereWall(normal=[0.0, 1.0, 0.0], offset=0.0),
        SphereWall(normal=[0.0, -1.0, 0.0], offset=-L),
        SphereWall(normal=[0.0, 0.0, 1.0], offset=0.0),
        SphereWall(normal=[0.0, 0.0, -1.0], offset=-L),
    ]


def initial_positions(n: int, r: float, seed: int = 12345) -> np.ndarray:
    """Place n spheres on a dense cubic grid in the bottom-centre of the box.

    The grid spacing is 1.95 r (a ~2.5 % overlap), so the pack starts in a
    consolidated, near-equilibrium state: the particles are already in contact
    and only have to relax their small initial overlaps over the 5000-step
    consolidation window (the contact oscillation period is ~2e-5 s, so 5000
    steps at dt ~ 7e-7 s spans ~180 periods -- ample for relaxation).  Starting
    overlap-free (spacing > 2 r) would leave the pack still free-falling well
    past step 5000, which is not a consolidated state.
    """
    per_side = int(round(n ** (1.0 / 3.0)))
    total = per_side ** 3
    if total < n:
        per_side += 1
        total = per_side ** 3
    spacing = 1.99 * r         # ~0.5 % overlap -> consolidated start
    extent = (per_side - 1) * spacing
    x0 = 0.5 * L - 0.5 * extent
    y0 = 0.5 * L - 0.5 * extent
    z0 = r                     # bottom layer touches the floor
    idx = np.arange(n)
    iz = idx // (per_side * per_side)
    iy = (idx // per_side) % per_side
    ix = idx % per_side
    pos = np.column_stack([
        x0 + ix * spacing,
        y0 + iy * spacing,
        z0 + iz * spacing,
    ])
    return pos


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="output results.json path")
    ap.add_argument("--steps", type=int, default=CONSOLIDATION_STEPS)
    ap.add_argument("--window", type=int, default=MEASURE_WINDOW)
    ap.add_argument("--sample-every", type=int, default=10,
                    help="measure every k-th step inside the window")
    ap.add_argument("--gravity", type=float, default=9.81,
                    help="gravity magnitude (0.0 = gravity-free control)")
    ap.add_argument("--seed", type=int, default=12345)
    args = ap.parse_args()

    g = np.array([0.0, 0.0, -args.gravity])
    walls = build_walls()
    pos = initial_positions(N_PARTICLES, RADIUS, seed=args.seed)
    radii = np.full(N_PARTICLES, RADIUS)

    mat = ContactMaterial(e_star=E_STAR, g_star=4.0e8, mu=MU,
                          mu_rolling=MU_ROLLING, restitution=RESTITUTION,
                          normal_law="hertz")
    cfg = SpherePackConfig(material=mat, gravity=g,
                           damping_global=200.0, damping_rotational=0.0)
    pack = SpherePack(pos, radii, DENSITY, walls, cfg)
    dt = pack.dt

    # ------------------------------------------------------------------ run
    t0 = time.time()
    win = args.window
    P_vir_hist = []
    P_wall_hist = []
    step_hist = []
    full_virial_hist = []      # C + W_n + G  (N m)
    full_virial_scale_hist = []  # max(|C|, |W_n + G|)  (N m) -- stress_balance norm
    net_force_hist = []
    net_torque_hist = []
    wall_force_hist = []

    for step in range(1, args.steps + 1):
        pack.step()
        if step > args.steps - win and (step % args.sample_every == 0):
            diag = pack.pressure_diagnostics()
            P_vir = diag["contact_virial"] / (3.0 * V_BOX)
            P_wall = diag["wall_pressure_sum"] / A_BOX
            # full virial: contact + wall(normal part) + gravity
            gravity_virial = float(np.sum(pack.mass * (g @ pack.pos.T)))
            full_virial = (diag["contact_virial"]
                           + diag["wall_virial_normal"]
                           + gravity_virial)
            # stress_balance-style scale: max(|internal|, |external|) where
            # external = wall virial + body (gravity) virial.
            w_ext = diag["wall_virial_normal"] + gravity_virial
            scale = max(abs(diag["contact_virial"]), abs(w_ext), 1e-30)
            # net force / net torque on the system (force-balance invariants).
            # For a static packing both must be at the machine-noise level:
            # the contact forces cancel in pairs (Newton III) and the wall
            # forces balance the weight.
            f_c, t_c = pack.contact_forces()
            net_force_vec = f_c.sum(axis=0) + (pack.mass[:, None] * g).sum(axis=0)
            net_force = float(np.linalg.norm(net_force_vec))
            net_torque = float(np.linalg.norm(t_c.sum(axis=0)))
            P_vir_hist.append(P_vir)
            P_wall_hist.append(P_wall)
            step_hist.append(step)
            full_virial_hist.append(full_virial)
            full_virial_scale_hist.append(scale)
            net_force_hist.append(net_force)
            net_torque_hist.append(net_torque)
            wall_force_hist.append(diag["wall_pressure_sum"])
    wall_time = time.time() - t0

    P_vir_hist = np.asarray(P_vir_hist)
    P_wall_hist = np.asarray(P_wall_hist)
    full_virial_hist = np.asarray(full_virial_hist)
    full_virial_scale_hist = np.asarray(full_virial_scale_hist)
    net_force_hist = np.asarray(net_force_hist)
    net_torque_hist = np.asarray(net_torque_hist)
    wall_force_hist = np.asarray(wall_force_hist)

    # ------------------------------------------------------------- metrics
    P_vir_mean = float(np.mean(P_vir_hist))
    P_wall_mean = float(np.mean(P_wall_hist))
    P_wall_std = float(np.std(P_wall_hist))
    P_wall_mean_abs = float(np.mean(np.abs(P_wall_hist)))
    consolidated = bool(P_wall_std < 0.05 * P_wall_mean_abs) if P_wall_mean_abs > 0 else False

    # the as-registered benchmark quantity: two-term relative difference
    if abs(P_wall_mean) > 1e-30:
        rel_diff = abs(P_vir_mean - P_wall_mean) / abs(P_wall_mean)
    else:
        rel_diff = float("nan")

    # the corrected benchmark quantity: full virial balance |C + W + G| / scale
    # (mean over the window = consolidation noise level; max = transient peak)
    full_virial_rel = np.abs(full_virial_hist) / full_virial_scale_hist
    full_virial_mean_rel = float(np.mean(full_virial_rel))
    full_virial_max_rel = float(np.max(full_virial_rel))
    full_virial_end_rel = float(full_virial_rel[-1]) if len(full_virial_rel) else float("nan")

    total_weight = float(np.sum(pack.mass) * args.gravity)

    results = {
        "code": "DEM-VIRIAL-PRESSURE-IDENTITY",
        "params": {
            "box_side_m": L,
            "radius_m": RADIUS,
            "density_kg_m3": DENSITY,
            "gravity_m_s2": args.gravity,
            "n_particles": N_PARTICLES,
            "contact_law": "Hertz + dashpot",
            "e_star_Pa": E_STAR,
            "mu": MU,
            "restitution": RESTITUTION,
            "consolidation_steps": args.steps,
            "measure_window_steps": win,
            "dt_s": dt,
            "seed": args.seed,
        },
        "measured": {
            "P_vir_mean_Pa": P_vir_mean,
            "P_wall_mean_Pa": P_wall_mean,
            "P_wall_std_Pa": P_wall_std,
            "P_wall_std_over_mean": (P_wall_std / P_wall_mean_abs
                                     if P_wall_mean_abs > 0 else float("nan")),
            "consolidated": consolidated,
            "contact_virial_Nm": P_vir_mean * 3.0 * V_BOX,
            "wall_pressure_sum_N": P_wall_mean * A_BOX,
            "total_weight_N": total_weight,
            "n_contacts_mean": None,  # filled below
        },
        "invariants": {
            "full_virial_mean_rel": full_virial_mean_rel,
            "full_virial_max_rel": full_virial_max_rel,
            "full_virial_end_rel": full_virial_end_rel,
            "net_force_max_N": float(np.max(net_force_hist)),
            "net_torque_max_Nm": float(np.max(net_torque_hist)),
        },
        "benchmark": {
            "quantity": "virial_vs_wall_pressure_rel_diff",
            "ref_value": 0.0,
            "rel_tol": REL_TOL,
            "got": rel_diff,
            "pass": bool(consolidated and rel_diff <= REL_TOL),
            "note": "as-registered two-term identity; NOT a valid virial-theorem "
                    "statement under gravity (see corrected_benchmark).",
        },
        "corrected_benchmark": {
            "quantity": "full_virial_balance_rel",
            "ref_value": 0.0,
            "rel_tol": REL_TOL,
            "got_mean": full_virial_mean_rel,
            "got_max": full_virial_max_rel,
            "got_end": full_virial_end_rel,
            "pass": bool(consolidated and full_virial_mean_rel <= REL_TOL),
            "note": "full virial C + W + G = 0 (Clausius; stress_balance form "
                    "W_int = W_ext with body forces). Mean over window = "
                    "consolidation noise level.",
        },
        "runtime_s": wall_time,
    }

    # downsampled time series (for report figures / convergence inspection)
    keep = max(1, len(P_vir_hist) // 100)
    results["series"] = {
        "steps": [int(x) for x in step_hist[::keep]],
        "P_vir_Pa": [float(x) for x in P_vir_hist[::keep]],
        "P_wall_Pa": [float(x) for x in P_wall_hist[::keep]],
        "full_virial_rel": [float(x) for x in full_virial_rel[::keep]],
    }

    out = pathlib.Path(args.out) if args.out else \
        pathlib.Path(__file__).parent / "results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results["measured"], indent=2))
    print(json.dumps(results["benchmark"], indent=2))
    print(json.dumps(results["corrected_benchmark"], indent=2))
    print(f"[runtime {wall_time:.1f}s] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
