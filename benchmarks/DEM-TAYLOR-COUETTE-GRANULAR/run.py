#!/usr/bin/env python3
"""DEM-TAYLOR-COUETTE-GRANULAR benchmark runner (m30920, round 1).

Granular Taylor-Couette flow: 2-D disks in an annulus (Ri, Ro), inner
cylinder rotating at Omega, outer stationary.  In the narrow-gap limit
(b = Ro/Ri = 1.1) the tangential velocity profile should approach the
Newtonian Couette solution; the benchmark checks

  1. velocity_mid_gap      vs 0.025 m/s (narrow-gap Couette, L&L Sec. 29),
                           rel_tol 5 %;
  2. velocity_profile_linearity: R^2 of the linear fit v_theta(r) >= 0.99.

Reuses ``tensordem.granular2d.engine.DiskSystem`` (deterministic
Hertz-Mindlin + rolling-resistance 2-D disk engine).  The inner cylinder
is a 128-segment polyline wall with per-segment ``wall_velocity`` (rigid
rotation, refreshed every step); the outer cylinder is a static 128-segment
hull.  No new solver code is introduced.

Spec deviations (see case.json, spec_deviations):
  * n_particles 5000 -> 300 (spec value gives packing fraction 9.52,
    infeasible; geometric maximum ~329).
  * kn 3e4 (engine default) -> 5e3 (engine default is unstable at the
    spec dt = 1e-5 s).
  * gravity = 0 (horizontal cell; spec silent).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for _p in (str(REPO / "src"),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tensordem.granular2d.engine import DiskConfig, DiskSystem  # noqa: E402

BENCH_DIR = Path(__file__).resolve().parent


# ----------------------------------------------------------------- geometry
def circle_segments(R: float, n_seg: int, phase: float = 0.0) -> np.ndarray:
    """Closed polyline circle of radius R as (S, 2, 2) segments."""
    ang = phase + 2.0 * np.pi * np.arange(n_seg) / n_seg
    p = R * np.stack([np.cos(ang), np.sin(ang)], axis=1)
    return np.stack([p, np.roll(p, -1, axis=0)], axis=1)


def rotating_wall_velocity(segs: np.ndarray, Omega: float) -> np.ndarray:
    """Rigid-body velocity Omega x p at each segment midpoint (S, 2)."""
    mid = 0.5 * (segs[:, 0, :] + segs[:, 1, :])
    return Omega * np.stack([-mid[:, 1], mid[:, 0]], axis=1)


def place_disks(Ri: float, Ro: float, rp: float, n_target: int, seed: int,
                overlap_factor: float = 0.99, max_batches: int = 400) -> np.ndarray:
    """Rejection-sample non-overlapping disk centers in the center annulus.

    Uniform in area over [Ri+rp, Ro-rp]; minimum center distance
    2*rp*overlap_factor (slight initial overlap is relaxed by the DEM).
    """
    rng = np.random.default_rng(seed)
    rmin, rmax = Ri + rp, Ro - rp
    rmin2, rmax2 = rmin * rmin, rmax * rmax
    min_d2 = (2.0 * rp * overlap_factor) ** 2
    placed = np.zeros((0, 2))
    for _ in range(max_batches):
        if len(placed) >= n_target:
            break
        batch = 4000
        u = rng.random(batch)
        r = np.sqrt(rmin2 + u * (rmax2 - rmin2))
        th = rng.random(batch) * 2.0 * np.pi
        cand = np.stack([r * np.cos(th), r * np.sin(th)], axis=1)
        if len(placed) == 0:
            ok = np.ones(batch, dtype=bool)
        else:
            d2 = ((cand[:, None, :] - placed[None, :, :]) ** 2).sum(axis=2)
            ok = d2.min(axis=1) >= min_d2
        order = np.where(ok)[0]
        rng.shuffle(order)
        for idx in order:
            if len(placed) >= n_target:
                break
            placed = np.vstack([placed, cand[idx]])
    return placed


# ------------------------------------------------------------------- driver
def run(args) -> dict:
    Ri, Ro, rp = args.Ri, args.Ro, args.rp
    Omega = args.Omega
    nseg = args.nseg

    pos = place_disks(Ri, Ro, rp, args.n_particles, args.seed)
    n = len(pos)
    if n < 0.9 * args.n_particles:
        print(f"WARNING: placed {n} disks < 0.9*requested {args.n_particles}; "
              f"annulus is over-filled for the request", flush=True)
    radii = np.full(n, rp)

    cfg = DiskConfig(kn=args.kn, kt_ratio=0.5, zeta=args.zeta, mu=args.mu,
                     mu_rolling=args.mu_rolling, density=args.density,
                     gravity=(0.0, 0.0), dt=args.dt)
    inner = circle_segments(Ri, nseg)
    outer = circle_segments(Ro, nseg)
    sys_ = DiskSystem(pos, radii, cfg, walls=inner, hull=outer,
                      wall_velocity=rotating_wall_velocity(inner, Omega))
    print(f"n={n}  phi={n*math.pi*rp**2/(math.pi*(Ro**2-Ri**2)):.3f}  "
          f"dt={sys_.dt:.3e}  recommended_dt={sys_.recommended_dt:.3e}", flush=True)

    n_steps = args.pilot if args.pilot > 0 else args.steps
    settle = min(args.settle_steps, n_steps)
    if args.pilot > 0:
        settle = n_steps // 2  # pilot: sample the second half only
    t0 = time.time()
    snaps: list[tuple[float, np.ndarray, np.ndarray]] = []
    for step in range(n_steps):
        phase = Omega * (step + 1) * args.dt
        inner = circle_segments(Ri, nseg, phase)
        sys_.walls = inner
        sys_.wall_velocity = rotating_wall_velocity(inner, Omega)
        sys_.step(1)
        if step >= settle and (step - settle) % args.sample_every == 0:
            r = np.linalg.norm(sys_.pos, axis=1)
            vth = (-sys_.vel[:, 0] * sys_.pos[:, 1]
                   + sys_.vel[:, 1] * sys_.pos[:, 0]) / r
            snaps.append((float(sys_.time), r, vth))
        if (step + 1) % 10000 == 0:
            r = np.linalg.norm(sys_.pos, axis=1)
            vth = (-sys_.vel[:, 0] * sys_.pos[:, 1]
                   + sys_.vel[:, 1] * sys_.pos[:, 0]) / r
            band = (r >= 0.5 * (Ri + Ro) - 0.1 * (Ro - Ri)) & \
                   (r <= 0.5 * (Ri + Ro) + 0.1 * (Ro - Ri))
            print(f"step {step+1:7d}  t={sys_.time:.4f}s  "
                  f"v_mid={vth[band].mean():.5f} m/s  "
                  f"wall_T={np.linalg.norm(sys_.wall_force)*Ri:.4f} N.m  "
                  f"({time.time()-t0:.1f}s)", flush=True)
    wall_time = time.time() - t0
    print(f"done: {n_steps} steps in {wall_time:.1f}s "
          f"({wall_time/n_steps*1e3:.2f} ms/step)", flush=True)

    # final snapshot for visualization (positions + tangential velocity)
    r_fin = np.linalg.norm(sys_.pos, axis=1)
    vth_fin = (-sys_.vel[:, 0] * sys_.pos[:, 1]
               + sys_.vel[:, 1] * sys_.pos[:, 0]) / r_fin
    snapshot = {"pos": sys_.pos.tolist(), "vtheta": vth_fin.tolist()}

    # ------------------------------------------------------------- analysis
    if args.pilot > 0 and len(snaps) == 0:
        return {"pilot": True, "params": {"wall_time_s": wall_time,
                                          "n_steps": n_steps,
                                          "ms_per_step": wall_time / n_steps * 1e3}}
    rmin_c, rmax_c = Ri + rp, Ro - rp
    rm = 0.5 * (Ri + Ro)
    band_lo, band_hi = rm - 0.1 * (Ro - Ri), rm + 0.1 * (Ro - Ri)

    # steady window: last 80 snapshots (or all if fewer)
    win = snaps[-80:] if len(snaps) > 80 else snaps
    all_r = np.concatenate([s[1] for s in win])
    all_v = np.concatenate([s[2] for s in win])

    band = (all_r >= band_lo) & (all_r <= band_hi)
    v_mid = float(all_v[band].mean())
    v_mid_se = float(all_v[band].std(ddof=1) / math.sqrt(band.sum()))

    # binned profile (6 bins over the particle-center range)
    edges = np.linspace(rmin_c, rmax_c, 7)
    bin_r, bin_v, bin_n = [], [], []
    for b in range(6):
        m = (all_r >= edges[b]) & (all_r < edges[b + 1])
        if b == 5:
            m = (all_r >= edges[b]) & (all_r <= edges[b + 1])
        if m.sum() > 0:
            bin_r.append(float(all_r[m].mean()))
            bin_v.append(float(all_v[m].mean()))
            bin_n.append(int(m.sum()))
    bin_r = np.array(bin_r)
    bin_v = np.array(bin_v)
    bin_n = np.array(bin_n)

    a, c = np.polyfit(bin_r, bin_v, 1)
    pred = a * bin_r + c
    ss_res = float(np.sum((bin_v - pred) ** 2))
    ss_tot = float(np.sum((bin_v - bin_v.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    shear_rate = float(a)  # dv_theta/dr from the linear fit

    # convergence check: first vs last quarter of the steady window
    nq = max(1, len(win) // 4)
    def _band_mean(snaps_part):
        vals = [s[2][(s[1] >= band_lo) & (s[1] <= band_hi)] for s in snaps_part]
        return float(np.concatenate(vals).mean())
    v_mid_early = _band_mean(win[:nq])
    v_mid_late = _band_mean(win[-nq:])

    # reference values (verified 2026-12-08, m30920)
    v_exact_mid = Omega * Ri**2 * (Ro**2 - rm**2) / (rm * (Ro**2 - Ri**2))
    ref_mid = 0.025  # spec narrow-gap reference (L&L Sec. 29)
    rel_err_mid = abs(v_mid - ref_mid) / ref_mid
    pass_mid = rel_err_mid <= 0.05
    pass_lin = r2 >= 0.99
    verdict = "PASS" if (pass_mid and pass_lin) else "FAIL"

    out = {
        "case": "DEM-TAYLOR-COUETTE-GRANULAR",
        "mission_id": "m30920",
        "round": 1,
        "params": {
            "Ri": Ri, "Ro": Ro, "Omega": Omega, "rp": rp,
            "n_particles_requested": args.n_particles, "n_particles": n,
            "packing_fraction": float(n * math.pi * rp**2 / (math.pi * (Ro**2 - Ri**2))),
            "dt": args.dt, "n_steps": n_steps, "kn": args.kn, "mu": args.mu,
            "zeta": args.zeta, "mu_rolling": args.mu_rolling,
            "density": args.density, "seed": args.seed, "nseg": nseg,
            "settle_steps": settle, "sample_every": args.sample_every,
            "wall_time_s": wall_time,
        },
        "ref": {
            "velocity_mid_gap": ref_mid,
            "velocity_mid_gap_exact_newtonian": float(v_exact_mid),
            "velocity_profile_linearity": 1.0,
            "linearity_threshold": 0.99,
        },
        "got": {
            "velocity_mid_gap": v_mid,
            "velocity_mid_gap_std_err": v_mid_se,
            "velocity_profile_linearity_R2": float(r2),
            "shear_rate_local_fit_slope_1_s": shear_rate,
            "profile_r": bin_r.tolist(),
            "profile_vtheta": bin_v.tolist(),
            "profile_n": bin_n.tolist(),
            "v_mid_early_window": v_mid_early,
            "v_mid_late_window": v_mid_late,
            "n_snapshots": len(snaps),
            "n_snapshots_in_window": len(win),
            "snapshot": snapshot,
        },
        "rel_error": {
            "velocity_mid_gap": float(rel_err_mid),
        },
        "tolerance": {"rel_tol": 0.05, "quantity": "velocity_mid_gap"},
        "pass": {"velocity_mid_gap": bool(pass_mid),
                 "velocity_profile_linearity": bool(pass_lin)},
        "verdict": verdict,
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--Ri", type=float, default=0.05)
    ap.add_argument("--Ro", type=float, default=0.055)
    ap.add_argument("--Omega", type=float, default=1.0)
    ap.add_argument("--np", dest="n_particles", type=int, default=300)
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--dt", type=float, default=1e-5)
    ap.add_argument("--rp", type=float, default=0.001)
    ap.add_argument("--density", type=float, default=2500.0)
    ap.add_argument("--mu", type=float, default=0.5)
    ap.add_argument("--kn", type=float, default=5.0e3)
    ap.add_argument("--zeta", type=float, default=0.2)
    ap.add_argument("--mu_rolling", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--settle-steps", type=int, default=20000)
    ap.add_argument("--sample-every", type=int, default=500)
    ap.add_argument("--nseg", type=int, default=128)
    ap.add_argument("--pilot", type=int, default=0,
                    help="run only N steps (pilot/timing mode, no verdict)")
    args = ap.parse_args()

    out = run(args)
    if args.pilot > 0:
        print(json.dumps(out, indent=2))
        return

    (BENCH_DIR / "results.json").write_text(json.dumps(out, indent=2))
    verdict = {
        "mission_id": "m30920",
        "round": 1,
        "verdict": out["verdict"],
        "ref": {
            "velocity_mid_gap": out["ref"]["velocity_mid_gap"],
            "velocity_profile_linearity": out["ref"]["velocity_profile_linearity"],
            "source": ("Landau & Lifshitz, Fluid Mechanics, 2nd ed., Sec. 29 "
                       "(narrow-gap Couette); Batchelor, An Introduction to "
                       "Fluid Dynamics, Sec. 4.3 (linearity)"),
        },
        "got": {
            "velocity_mid_gap": out["got"]["velocity_mid_gap"],
            "velocity_profile_linearity_R2": out["got"]["velocity_profile_linearity_R2"],
            "shear_rate_local_fit_slope_1_s": out["got"]["shear_rate_local_fit_slope_1_s"],
        },
        "rel_error": out["rel_error"],
        "tolerance": out["tolerance"],
        "repro_cmd": ("PYTHONPATH=src python benchmarks/DEM-TAYLOR-COUETTE-GRANULAR/run.py "
                      "--Ri 0.05 --Ro 0.055 --Omega 1.0 --np 300 --steps 100000"),
        "artifacts": [
            "benchmarks/DEM-TAYLOR-COUETTE-GRANULAR/case.json",
            "benchmarks/DEM-TAYLOR-COUETTE-GRANULAR/run.py",
            "benchmarks/DEM-TAYLOR-COUETTE-GRANULAR/results.json",
        ],
        "notes": (
            "Spec deviations: (1) n_particles 5000 -> 300: spec value gives packing "
            "fraction 9.52 in the annulus (infeasible; geometric maximum ~329 at "
            "touching). (2) kn 3e4 (engine default) -> 5e3: engine default unstable at "
            "spec dt=1e-5 s (recommended_dt=4.43e-6 s). (3) gravity=0 (horizontal cell, "
            "spec silent). Reference check: exact Newtonian Couette solution gives "
            "v(mid-gap)=0.024376 m/s, 2.49% below the spec narrow-gap reference 0.025 "
            "m/s (inside the 5% tolerance); spec reference retained. Engine: "
            "tensordem.granular2d.engine.DiskSystem (Hertz-Mindlin + rolling, "
            "deterministic); inner cylinder = 128-segment rotating polyline wall with "
            "per-segment wall_velocity, outer = static 128-segment hull."
        ),
    }
    (BENCH_DIR / "verdict.json").write_text(json.dumps(verdict, indent=2))
    print(json.dumps({"verdict": out["verdict"],
                      "v_mid": out["got"]["velocity_mid_gap"],
                      "rel_err_mid": out["rel_error"]["velocity_mid_gap"],
                      "R2": out["got"]["velocity_profile_linearity_R2"]}, indent=2))


if __name__ == "__main__":
    main()
