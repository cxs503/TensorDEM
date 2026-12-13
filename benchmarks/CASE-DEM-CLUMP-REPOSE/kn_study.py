#!/usr/bin/env python3
"""CASE-DEM-CLUMP-REPOSE R2: contact-stiffness (kn) parameter study.

Diagnostic for the R1 FAIL (dumbbell clump repose angle 21.16 deg vs 30 deg
reference).  Hypothesis: the default linear contact stiffness kn=150 N/m is
calibrated for cm-scale grains; for the R=1 mm / rho=2500 kg/m3 case it gives
impact penetration ~26% of R and pile-bottom penetration ~170% of R (5000
particles), i.e. a "squishy" pile that suppresses the clump shape effect.

This script sweeps kn over {150, 1e3, 3e3, 1e4, 3e4} N/m (dt scaled to
~0.05 * contact period for each) on the dumbbell pour and records the repose
angle, pile geometry and quiescence.  Every number is written to a JSON file
(no hand-typed values).

Run (single case, shardable)::

    PYTHONPATH=src python3 benchmarks/CASE-DEM-CLUMP-REPOSE/kn_study.py \
        --kn 1e4 --n 500 --seed 0 --out artifacts/CASE-DEM-CLUMP-REPOSE/kn_study

Run (full sweep)::

    PYTHONPATH=src python3 benchmarks/CASE-DEM-CLUMP-REPOSE/kn_study.py \
        --all --out artifacts/CASE-DEM-CLUMP-REPOSE/kn_study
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

R = 1.0e-3                # m, member radius
RHO = 2500.0              # kg/m3
H_POUR = 0.1              # m, release height
MU = 0.5                  # sliding friction
MU_ROLL = 0.3             # rolling friction
G = 9.81
Q_TOL = 0.01              # m/s, quiescence gate
FLOOR_HALF = 0.10         # m
POUR_T = 0.20             # s, free-fall pour duration
MAX_STEPS = 60000         # give-up cap
KN_SWEEP = (150.0, 1.0e3, 3.0e3, 1.0e4, 3.0e4)


def make_dumbbell() -> ClumpParticle:
    return ClumpParticle(
        (SphereMember(np.array([-R, 0.0, 0.0]), R),
         SphereMember(np.array([+R, 0.0, 0.0]), R)),
        density=RHO, name="dumbbell",
    )


def dt_for(kn: float) -> float:
    """dt ~ 0.05 * contact period (semi-implicit Euler stability margin)."""
    m_eff = 0.5 * RHO * 4.0 / 3.0 * math.pi * R ** 3
    T_c = 2.0 * math.pi / math.sqrt(kn / m_eff)
    return min(5.0e-5, 0.05 * T_c)


def run_case(kn: float, seed: int, *, n_target: int = 500,
             max_steps: int = MAX_STEPS) -> dict:
    dt = dt_for(kn)
    p0 = make_dumbbell()
    rng = np.random.default_rng(seed)
    # release box for ~n_target dumbbells (spacing = 1.02 * 2 * bounding_radius)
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
                        half=(FLOOR_HALF, FLOOR_HALF, 0.001),
                        mu=MU, name="floor")
    params = ContactParams(kn=kn, mu=MU, mu_roll=MU_ROLL,
                           rolling_model="coulomb", rolling_lever="com")
    sim = ClumpDEM(particles, pos, quats, obstacles=[floor],
                   params=params, dt=dt)
    t0 = time.time()
    pour_steps = int(POUR_T / dt)
    sim.run(pour_steps)
    quiesced = False
    tail = 0
    while sim.step_count < max_steps:
        sim.run(1000)
        tail += 1000
        vs = sim.velocity_spread()
        if tail >= 2000 and vs["mean_speed"] < Q_TOL:
            quiesced = True
            break
    m = measure_repose_angle(sim.pos)
    return {
        "kn": float(kn), "dt": float(dt), "seed": int(seed),
        "n_particles": int(n), "n_members": int(sim.n_members),
        "pour_steps": int(pour_steps), "tail_steps": int(tail),
        "total_steps": int(sim.step_count), "quiesced": bool(quiesced),
        "mean_speed_m_s": float(vs["mean_speed"]),
        "max_speed_m_s": float(vs["max_speed"]),
        "angle_profile_deg": (float(m["angle_profile_deg"])
                              if np.isfinite(m.get("angle_profile_deg", np.nan))
                              else None),
        "angle_hull_deg": (float(m["angle_hull_deg"])
                           if np.isfinite(m.get("angle_hull_deg", np.nan))
                           else None),
        "peak_height_m": float(m["peak_height"]),
        "max_radius_m": float(m["max_radius"]),
        "flank_points": int(m["flank_points"]),
        "wall_seconds": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kn", type=float, default=None,
                    help="single kn value (else full sweep)")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="artifacts/CASE-DEM-CLUMP-REPOSE/kn_study")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    kns = [args.kn] if args.kn is not None else list(KN_SWEEP)
    rows = []
    for kn in kns:
        print(f"[{time.strftime('%H:%M:%S')}] kn={kn:.0e} ...", flush=True)
        rows.append(run_case(kn, args.seed, n_target=args.n))
        print(f"  -> angle={rows[-1]['angle_profile_deg']} "
              f"quiesced={rows[-1]['quiesced']} "
              f"steps={rows[-1]['total_steps']} "
              f"wall={rows[-1]['wall_seconds']}s", flush=True)
    out = {"sweep": kns, "n_target": args.n, "seed": args.seed, "rows": rows}
    with open(out_dir / "kn_study.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {out_dir / 'kn_study.json'}")


if __name__ == "__main__":
    main()
