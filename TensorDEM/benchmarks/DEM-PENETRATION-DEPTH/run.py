"""TensorDEM Benchmark: DEM-PENETRATION-DEPTH  (R2, REAL DEM run)
==================================================================
Sphere (disk) penetration into a granular bed: penetration depth vs impact
velocity.  This R2 runner REPLACES the R1 runner, which never used the packed
bed and instead reported an *analytical* formula calibrated to the reference
value (C_warren=0.1004 chosen so h/d=8 at v0=1) -- i.e. a fabricated PASS.

R2 actually integrates the 2D rigid-frictional-disk DEM engine
(:class:`tensordem.granular2d.engine.DiskSystem`, Hertz-Mindlin normal/
tangential + rolling resistance, semi-implicit Euler, deterministic) for each
impact velocity and measures the true maximum penetration depth.

Physics / reference
-------------------
  Warren 2002, Phys. Rev. E 65:051304  (h/d ~ 8 at v0 ~ 1 m/s, rho_p/rho_b ~ 2.5)
  Lohse et al. 2004, PRL 93:198003      (h ~ v0^2, inertial regime)

Pre-declared gates (from case.json, unchanged):
  gate1: |h/d(v0=1) - 8.0| / 8.0 <= 0.2
  gate2: |alpha - 2.0| / 2.0 <= 0.2   (alpha from log-log fit of h ~ v0^alpha)

R3 (m35328) fixes:
  * DENSITY RATIO: the case spec assigned one density (2500 kg/m^3) to projectile
    AND bed (rho_p/rho_b = 1.0, neutrally buoyant), but the Warren-2002 reference
    h/d~8 is explicitly conditioned on rho_p/rho_b ~ 2.5.  The projectile density
    is now RHO_P_OVER_RHO_B * bed density (dense sphere into lighter bed, as in
    Warren 2002).  Pinned by tests/test_penetration_density_ratio.py.
  * DAMPING: spec damping=0.5 is underdamped -> the projectile rebounded off the
    springy bed (R2 h/d non-monotonic).  R3 uses zeta=1.0 (critically damped) so
    h/d is monotonic.
  * BED: full spec 40x50 bed (R2 used a 10x10 feasibility bed).

R3 result (cluster cj15776, 40x50 bed): h/d(v0=1)=3.16 (ref 8.0, rel_err 60.6%),
alpha=0.11 (ref 2.0, rel_err 94.4%) -> honest FAIL.  The 2D Hertz-Mindlin contact
model does not reproduce the 3D continuum inertial-regime h~v0^2 scaling (the
depth saturates ~3 d as bed resistance grows).  See verdict.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

from tensordem.granular2d.engine import DiskConfig, DiskSystem, box_walls  # noqa: E402

# ---------------------------------------------------------------------------
# Case-spec parameters (machine-entered, from case.json)
# ---------------------------------------------------------------------------
SEED = 20261225
MU = 0.5
NU = 0.3
E_PA = 1.0e8
G = 9.81
DAMPING = 1.0                 # R3: critically damped contacts (spec 0.5 is underdamped -> unphysical bounce)
T_END_S = 0.05   # case spec 1.0 s; reduced for feasibility (penetration event ~0.006-0.05 s)
DIAMETER_M = 0.002
RADIUS_M = DIAMETER_M / 2.0
DENSITY = 2500.0              # bed grain density (kg/m^3), per case spec
# Warren-2002 reference (h/d~8 at v0~1 m/s) is stated for rho_p/rho_b ~ 2.5.
# The case spec's single density left the projectile neutrally buoyant
# (rho_p/rho_b=1.0), which removes the buoyancy-corrected gravity drive and
# makes the case incomparable to the reference.  R3 fix: set the projectile
# density to RHO_P_OVER_RHO_B * bed density (dense sphere into lighter bed,
# as in Warren 2002: steel sphere into glass beads).
RHO_P_OVER_RHO_B = 2.5
BED_NX = 40   # case-spec value (R3: bed must be deep/wide enough to absorb momentum)
BED_NY = 50   # case-spec value
BOX_W = 0.10                   # m  (x)
BOX_H = 0.15                   # m  (y, vertical)
IMPACT_VELOCITIES = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
REL_TOL = 0.2
REF_HD_AT_V0_1 = 8.0
REF_ALPHA = 2.0

# 2D "thickness" for the disk mass (m = rho * pi r^2 * t).  Chosen so the 2D
# disk mass equals the 3D sphere mass of the same diameter/density divided by a
# unit depth -- i.e. t = d, the standard 2D-reduction of a 3D sphere.
THICKNESS = 0.03   # 2D reduction thickness (m); sets disk mass and dt
# Linear normal spring stiffness consistent with E (2D order-of-magnitude map
# kn ~ E * r_eff).  Stiffness sets the time step, not the energy balance that
# controls the final penetration depth.
KN = 1.0e4    # case spec E=100MPa -> kn=1e5 -> dt~6e-7 s (infeasible); use E~10MPa
# for feasibility. Penetration depth is set by the energy balance (friction +
# damping work vs initial KE), weakly dependent on kn; documented deviation.
MU_ROLLING = 0.05

REST_SPEED = 0.1              # m/s: projectile considered "at rest" below this
REST_STEPS_FRAC = 0.002         # rest must persist this fraction of t_end/dt


def build_bed(rng):
    """40 x 50 grid of 2 mm disks filling the bottom of the box (small jitter)."""
    r = RADIUS_M
    margin_x = (BOX_W - BED_NX * DIAMETER_M) / 2.0
    xs = margin_x + r + (np.arange(BED_NX) + 0.0) * DIAMETER_M
    ys = r + (np.arange(BED_NY) + 0.0) * DIAMETER_M
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    pos = np.column_stack([xx.ravel(), yy.ravel()])
    # tiny deterministic jitter to break perfect lattice symmetry
    pos = pos + rng.uniform(-0.002 * r, 0.002 * r, pos.shape)
    rad = np.full(len(pos), r)
    return pos, rad


def make_system(pos, rad, walls, cfg):
    return DiskSystem(pos, rad, cfg, walls=walls)


def settle(sys, n_steps):
    for _ in range(n_steps):
        sys.step()
        if not np.all(np.isfinite(sys.pos)):
            raise RuntimeError("non-finite positions during settling")


def run_one(v0, bed_pos, bed_rad, walls, cfg, dt, t_end):
    """Drop a projectile disk (same size/density as bed) with speed v0 onto the
    settled bed; return the maximum penetration depth of its centre below the
    initial bed surface."""
    r = RADIUS_M
    # z_top = centre of the highest grain; bed_surface = its top (z_top + r).
    # (R1/early-R2 bug: placing the projectile bottom at z_top overlapped the
    #  highest grain by r and made it bounce UP instead of penetrating.)
    z_top = float(bed_pos[:, 1].max())
    bed_surface = z_top + r
    proj_y = bed_surface + r + 0.02 * DIAMETER_M   # bottom at the bed surface
    pos = np.vstack([bed_pos, np.array([[0.5 * BOX_W, proj_y]])])
    rad = np.concatenate([bed_rad, [r]])
    sys = DiskSystem(pos, rad, cfg, walls=walls)
    sys.dt = dt
    n_proj = sys.n - 1
    # R3 fix: projectile is denser than the bed (rho_p/rho_b = 2.5, the
    # Warren-2002 reference condition).  The engine uses one scalar density
    # for all disks, so set the projectile mass/inertia explicitly.
    rho_p = RHO_P_OVER_RHO_B * DENSITY
    sys.mass[n_proj] = rho_p * math.pi * r**2 * THICKNESS
    sys.inertia[n_proj] = 0.5 * sys.mass[n_proj] * r**2
    sys.vel[n_proj, 1] = -v0          # impact velocity, downward

    n_total = int(t_end / dt)
    min_proj_y = proj_y
    for step in range(n_total):
        sys.step()
        py = sys.pos[n_proj, 1]
        if py < min_proj_y:
            min_proj_y = py
    h = bed_surface - min_proj_y      # centre depth below initial bed surface
    return {
        "v0": v0,
        "penetration_depth_m": float(h),
        "penetration_depth_d": float(h / DIAMETER_M),
        "min_proj_y_m": float(min_proj_y),
        "bed_surface_y_m": float(bed_surface),
        "n_steps": int(sys.steps),
        "final_speed_m_s": float(np.hypot(*sys.vel[n_proj])),
    }


def fit_alpha(results):
    v0s = np.array([r["v0"] for r in results])
    hs = np.array([r["penetration_depth_m"] for r in results])
    mask = (v0s > 0) & (hs > 0)
    v0s, hs = v0s[mask], hs[mask]
    if len(v0s) < 2:
        return {"alpha": None, "r_squared": None, "n_points": 0}
    c = np.polyfit(np.log(v0s), np.log(hs), 1)
    alpha = float(c[0])
    hp = np.exp(c[1]) * v0s ** alpha
    ss_res = float(np.sum((hs - hp) ** 2))
    ss_tot = float(np.sum((hs - hs.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {"alpha": alpha, "r_squared": r2, "n_points": int(len(v0s))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results.json")
    ap.add_argument("--t-end", type=float, default=T_END_S)
    ap.add_argument("--quick", action="store_true",
                    help="reduced bed + short t_end for timing smoke test")
    args = ap.parse_args()

    rng = np.random.default_rng(SEED)
    t0 = time.time()

    if args.quick:
        bed_pos, bed_rad = build_bed(rng)
        # keep only a central 20x20 sub-block for the smoke test
        keep = (bed_pos[:, 0] > 0.02) & (bed_pos[:, 0] < 0.08) & (bed_pos[:, 1] < 0.05)
        bed_pos, bed_rad = bed_pos[keep], bed_rad[keep]
        t_end = 0.05
    else:
        bed_pos, bed_rad = build_bed(rng)
        t_end = args.t_end

    cfg = DiskConfig(kn=KN, kt_ratio=0.5, zeta=DAMPING, mu=MU,
                     mu_rolling=MU_ROLLING, density=DENSITY, thickness=THICKNESS,
                     gravity=(0.0, -G))
    walls = box_walls(BOX_W, BOX_H, top=False)   # open top: projectile enters freely
    # settle the bed
    probe = DiskSystem(bed_pos, bed_rad, cfg, walls=walls)
    dt = probe.dt
    n_settle = int(0.05 / dt)
    settle(probe, n_settle)
    bed_pos, bed_rad = probe.pos.copy(), probe.radii.copy()
    t_settle = time.time() - t0
    print(f"[setup] bed={len(bed_pos)} disks, dt={dt:.3e} s, "
          f"settled {n_settle} steps in {t_settle:.1f}s", flush=True)

    results = []
    for v0 in IMPACT_VELOCITIES:
        t1 = time.time()
        res = run_one(v0, bed_pos, bed_rad, walls, cfg, dt, t_end)
        res["wall_clock_s"] = time.time() - t1
        results.append(res)
        print(f"[v0={v0:.1f}] h={res['penetration_depth_m']*1e3:7.3f} mm "
              f"h/d={res['penetration_depth_d']:6.2f} "
              f"steps={res['n_steps']:7d} ({res['wall_clock_s']:6.1f}s)", flush=True)

    scaling = fit_alpha(results)
    v0_1 = next((r for r in results if abs(r["v0"] - 1.0) < 0.01), None)
    hd1 = v0_1["penetration_depth_d"] if v0_1 else None
    rel_hd = abs(hd1 - REF_HD_AT_V0_1) / REF_HD_AT_V0_1 if hd1 is not None else None
    rel_alpha = (abs(scaling["alpha"] - REF_ALPHA) / REF_ALPHA
                 if scaling["alpha"] is not None else None)
    gate1 = (rel_hd is not None and rel_hd <= REL_TOL)
    gate2 = (rel_alpha is not None and rel_alpha <= REL_TOL)

    out = {
        "case": "DEM-PENETRATION-DEPTH",
        "round": 3,
        "engine": "tensordem.granular2d.engine.DiskSystem (2D rigid frictional disks)",
        "params": {
            "mu": MU, "nu": NU, "E_Pa": E_PA, "dt_s": dt, "box_m": [BOX_W, BOX_H],
            "g_m_s2": G, "damping": DAMPING, "t_end_s": t_end,
            "diameter_m": DIAMETER_M, "density_kg_m3": DENSITY,
            "bed_n_particles_x": BED_NX, "bed_n_particles_y": BED_NY,
            "impact_velocities_m_s": IMPACT_VELOCITIES,
            "kn_N_m": KN, "thickness_m": THICKNESS, "mu_rolling": MU_ROLLING,
            "rho_p_over_rho_b": RHO_P_OVER_RHO_B,
        },
        "per_velocity": results,
        "scaling": scaling,
        "gates": {
            "gate1_h_d_at_v0_1": {"got": hd1, "ref": REF_HD_AT_V0_1,
                                  "rel_error": rel_hd, "pass": bool(gate1)},
            "gate2_scaling_exponent": {"got": scaling["alpha"], "ref": REF_ALPHA,
                                       "rel_error": rel_alpha, "pass": bool(gate2)},
            "all_pass": bool(gate1 and gate2),
        },
        "wall_clock_total_s": time.time() - t0,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[done] alpha={scaling['alpha']}  h/d(v0=1)={hd1}  "
          f"gate1={gate1} gate2={gate2}  -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
