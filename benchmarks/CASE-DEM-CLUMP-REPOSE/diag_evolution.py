#!/usr/bin/env python3
"""CASE-DEM-CLUMP-REPOSE R2: pile-evolution diagnostic.

Tracks the dumbbell pile's repose angle / height / radius over time during the
settle phase, to see whether the pile is still flowing when the quiescence gate
fires (and whether the low R1/R2 angle is a *settling* artefact or a *steady*
state).

Run::

    PYTHONPATH=src python3 benchmarks/CASE-DEM-CLUMP-REPOSE/diag_evolution.py \
        --kn 1e4 --n 300 --seed 0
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
)

R = 1.0e-3
RHO = 2500.0
H_POUR = 0.1
MU = 0.5
MU_ROLL = 0.3
Q_TOL = 0.01


def make_dumbbell() -> ClumpParticle:
    return ClumpParticle(
        (SphereMember(np.array([-R, 0.0, 0.0]), R),
         SphereMember(np.array([+R, 0.0, 0.0]), R)),
        density=RHO, name="dumbbell",
    )


def run_evolution(kn: float, seed: int, *, n_target: int = 300,
                  max_steps: int = 60000) -> dict:
    p0 = make_dumbbell()
    m_eff = 0.5 * RHO * 4.0 / 3.0 * math.pi * R ** 3
    T_c = 2.0 * math.pi / math.sqrt(kn / m_eff)
    dt = min(5.0e-5, 0.05 * T_c)
    rng = np.random.default_rng(seed)
    box_half = 0.016
    pos, _ = lattice_packing(
        p0,
        (-box_half, -box_half, H_POUR - box_half),
        (box_half, box_half, H_POUR + box_half),
        spacing=(1.02 * 2.0 * p0.bounding_radius,) * 3,
        jitter=2e-5, rng=rng,
    )
    n = len(pos)
    quats = random_quaternions(n, rng)
    particles = [make_dumbbell() for _ in range(n)]
    floor = BoxObstacle(center=(0.0, 0.0, -0.001),
                        half=(0.1, 0.1, 0.001), mu=MU, name="floor")
    params = ContactParams(kn=kn, mu=MU, mu_roll=MU_ROLL,
                           rolling_model="coulomb", rolling_lever="com")
    sim = ClumpDEM(particles, pos, quats, obstacles=[floor],
                   params=params, dt=dt)
    t0 = time.time()
    sim.run(int(0.20 / dt))          # pour (free fall + collapse)
    # ---- evolution tracking --------------------------------------------- #
    samples = []
    probe_every = 2000
    while sim.step_count < max_steps:
        sim.run(probe_every)
        m = measure_repose_angle(sim.pos)
        vs = sim.velocity_spread()
        samples.append({
            "t_s": round(sim.time, 4),
            "steps": int(sim.step_count),
            "angle_profile_deg": (float(m["angle_profile_deg"])
                                  if np.isfinite(m.get("angle_profile_deg", np.nan))
                                  else None),
            "angle_hull_deg": (float(m["angle_hull_deg"])
                               if np.isfinite(m.get("angle_hull_deg", np.nan))
                               else None),
            "peak_height_m": float(m["peak_height"]),
            "max_radius_m": float(m["max_radius"]),
            "mean_speed_m_s": float(vs["mean_speed"]),
            "max_speed_m_s": float(vs["max_speed"]),
        })
        if vs["mean_speed"] < Q_TOL and sim.step_count > 20000:
            break
    return {
        "kn": float(kn), "dt": float(dt), "seed": int(seed),
        "n_particles": int(n),
        "samples": samples,
        "wall_seconds": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kn", type=float, default=1.0e4)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = run_evolution(args.kn, args.seed, n_target=args.n)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
