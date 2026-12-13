#!/usr/bin/env python3
"""CASE-DEM-CLUMP-REPOSE R2: mechanical diagnostic for the low repose angle.

Runs a small (n~100) dumbbell pour and reports:
* pile geometry (height / radius / measured angle),
* mean |x_contact - x_com| rolling lever (com) vs member radius,
* mean contact penetration as a fraction of R,
* dumbbell orientation (mean |axis_z| -- 0 = flat, 1 = standing).

Run::

    PYTHONPATH=src python3 benchmarks/CASE-DEM-CLUMP-REPOSE/diag_mechanics.py \
        --kn 1e4 --n 100 --seed 0
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tensordem.particle.clump import (  # noqa: E402
    ClumpParticle,
    SphereMember,
    random_quaternions,
)
from tensordem.particle.clump_dem import (  # noqa: E402
    ClumpDEM,
    lattice_packing,
    measure_repose_angle,
)
from tensordem.contact.clump_contact import (  # noqa: E402
    BoxObstacle,
    ContactParams,
    member_pair_candidates,
    merge_junction_candidates,
)
from tensordem.contact import rolling_static  # noqa: E402

R = 1.0e-3
RHO = 2500.0
H_POUR = 0.1
MU = 0.5
MU_ROLL = 0.3


def make_dumbbell() -> ClumpParticle:
    return ClumpParticle(
        (SphereMember(np.array([-R, 0.0, 0.0]), R),
         SphereMember(np.array([+R, 0.0, 0.0]), R)),
        density=RHO, name="dumbbell",
    )


def run_diag(kn: float, seed: int, *, n_target: int = 100) -> dict:
    p0 = make_dumbbell()
    m_eff = 0.5 * RHO * 4.0 / 3.0 * math.pi * R ** 3
    T_c = 2.0 * math.pi / math.sqrt(kn / m_eff)
    dt = min(5.0e-5, 0.05 * T_c)
    rng = np.random.default_rng(seed)
    box_half = 0.012
    pos, _ = lattice_packing(
        p0,
        (-box_half, -box_half, H_POUR - box_half),
        (box_half, box_half, H_POUR + box_half),
        spacing=(1.02 * 2.0 * p0.bounding_radius,) * 3,
        jitter=2e-5, rng=rng,
    )
    n = len(pos)
    quats = random_quaternions(n, rng)
    particles = [make_dumbbell() for _ in range(len(pos))]
    floor = BoxObstacle(center=(0.0, 0.0, -0.001),
                        half=(0.1, 0.1, 0.001), mu=MU, name="floor")
    params = ContactParams(kn=kn, mu=MU, mu_roll=MU_ROLL,
                           rolling_model="coulomb", rolling_lever="com")
    sim = ClumpDEM(particles, pos, quats, obstacles=[floor],
                   params=params, dt=dt)
    t0 = time.time()
    sim.run(int(0.20 / dt))
    while sim.step_count < 20000:
        sim.run(1000)
        if sim.velocity_spread()["mean_speed"] < 0.01:
            break
    m = measure_repose_angle(sim.pos)

    # ---- diagnostics ----------------------------------------------------- #
    # orientation: |axis_z| of each body (0 = flat, 1 = standing)
    rot = sim.rotation_matrices()
    axis_z = np.abs(rot[:, 2, 2])
    # contact lever arms (com) and penetration, sampled over 50 steps
    levers, pens = [], []
    for _ in range(50):
        sim.step()
        mc = sim.member_centers()
        bi = sim.body_of_member
        cand = member_pair_candidates(mc, sim.member_radius, bi)
        if len(cand["i"]) == 0:
            continue
        group_keys = (bi[cand["i"]].astype(np.int64) * sim.n_bodies
                      + bi[cand["j"]])
        kept, _ = merge_junction_candidates(
            cand, sim.member_radius, merge_angle_deg=params.merge_angle_deg,
            group_keys=group_keys)
        mi, mj = kept["i"], kept["j"]
        if len(mi) == 0:
            continue
        b_i = bi[mi]
        r_eff = sim.member_radius[mi] * sim.member_radius[mj] / (
            sim.member_radius[mi] + sim.member_radius[mj])
        lever = rolling_static.rolling_lever_arm(
            kept["point"], sim.pos[b_i], r_eff, "com")
        levers.extend((lever / R).tolist())
        pens.extend((kept["penetration"] / R).tolist())
    return {
        "kn": float(kn), "dt": float(dt), "seed": int(seed),
        "n_particles": int(n),
        "angle_profile_deg": (float(m["angle_profile_deg"])
                              if np.isfinite(m.get("angle_profile_deg", np.nan))
                              else None),
        "peak_height_m": float(m["peak_height"]),
        "max_radius_m": float(m["max_radius"]),
        "mean_axis_z": float(np.mean(axis_z)),
        "mean_com_lever_over_R": float(np.mean(levers)) if levers else None,
        "mean_penetration_over_R": float(np.mean(pens)) if pens else None,
        "wall_seconds": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kn", type=float, default=1.0e4)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = run_diag(args.kn, args.seed, n_target=args.n)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
