#!/usr/bin/env python3
"""m35188 DEM-ROTATING-DRUM-REGIME: run ONE Froude point of the regime-map sweep.

The execution config (geometry, material, dt, revolutions, seed, classifier) is
frozen in case.json (execution block) BEFORE any production run. This script only
reads that config and the spec's Froude grid; it contains no tunable knobs.

Usage (single point, cluster-shardable):
  PYTHONPATH=src python benchmarks/DEM-ROTATING-DRUM-REGIME/run_point.py \
      --idx 0 --n 7 --out artifacts/DEM-ROTATING-DRUM-REGIME/point_0.json

Optional overrides (sensitivity jobs only, recorded in the output):
  --dt 5e-6   --seed 7
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "src")))

from tensordem.drum_flow.kernel import DrumConfig  # noqa: E402
from tensordem.drum_flow.regimes import (  # noqa: E402
    MEASURED_REGIME_THRESHOLDS,
    classify_froude_literature,
    classify_measured,
    simulate_point,
)


def build_config(case: dict, dt_override: float | None = None) -> DrumConfig:
    """DrumConfig from the frozen execution block of case.json (SI units)."""
    p = case["params"]
    ex = case["execution"]
    r = p["diameter_m"] / 2.0
    return DrumConfig(
        radius=p["drum_radius_m"],
        particle_radius=r,
        density=p["density_kg_m3"],
        thickness=p["drum_length_m"],
        kn=2.0 * p["E_Pa"] * r / (1.0 - p["nu"] ** 2),
        kt_ratio=ex["kt_ratio"],
        restitution=ex["restitution"],
        mu=p["mu"],
        mu_wall=p["mu"],
        mu_rolling=ex["mu_rolling"],
        c_rolling=ex["c_rolling"],
        gravity=p["g_m_s2"],
        dt=ex["dt_s"] if dt_override is None else dt_override,
        skin=0.0015,
        rebuild_every=10,
    )


def run_point(case: dict, fr: float, seed: int, dt_override: float | None = None) -> dict:
    cfg = build_config(case, dt_override)
    ex = case["execution"]
    t0 = time.time()
    revs = ex["revolutions_per_point"][f"{fr:g}"]
    res = simulate_point(
        fill=case["params"]["fill_fraction"],
        fr=fr,
        cfg=cfg,
        revolutions=revs,
        measure_last=ex["measure_last"],
        settle_time=ex["settle_time_s"],
        seed=seed,
        sample_every=ex["sample_every"],
    )
    obs = {
        "r_p05_over_R": res["observables"]["r_p05_over_R"],
        "upper_flight_fraction": res["flight_upper_fraction"],
        "wall_velocity_ratio": res["observables"]["wall_velocity_ratio"],
        "airborne_fraction": res["observables"]["airborne_fraction"],
    }
    regime_measured = classify_measured(obs, MEASURED_REGIME_THRESHOLDS)
    return {
        "fr": float(fr),
        "omega": float(res["omega"]),
        "period_s": float(2.0 * 3.141592653589793 / res["omega"]),
        "n_particles": int(res["n_particles"]),
        "fill_realised": float(res["fill_realised"]),
        "steps": int(res["steps"]),
        "dt_s": float(cfg.dt),
        "revolutions": float(revs),
        "seed": int(seed),
        "kn_N_m": float(cfg.kn),
        "observables": obs,
        "regime_measured": regime_measured,
        "regime_kinematic_in32": res["regime_kinematic"],
        "regime_froude_band": res["regime_froude"],
        "regime_literature": classify_froude_literature(fr),
        "omega_bulk_over_omega": res["omega_bulk_over_omega"],
        "ledger": res["ledger"],
        "wall_time_s": float(time.time() - t0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--idx", type=int, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dt", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    case = json.load(open(os.path.join(HERE, "case.json")))
    frs = case["params"]["froude_numbers"]
    fr = frs[args.idx % len(frs)]
    seed = case["execution"]["seed"] if args.seed is None else args.seed

    point = run_point(case, fr, seed, args.dt)
    if args.tag:
        point["tag"] = args.tag

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(point, f, indent=1)
    print(json.dumps({
        "fr": point["fr"], "regime_measured": point["regime_measured"],
        "n_particles": point["n_particles"], "steps": point["steps"],
        "wall_time_s": round(point["wall_time_s"], 1),
        "out": args.out,
    }))


if __name__ == "__main__":
    main()
