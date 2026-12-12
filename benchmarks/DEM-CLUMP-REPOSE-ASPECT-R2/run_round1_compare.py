#!/usr/bin/env python3
"""M108.3 (r2): round-1 (fixed-tail) protocol comparison for the clump repose case.

Runs the round-1 lifted-box protocol (fixed 1200-step tail, no quiescence gate)
for the sphere and AR1.5 clump, to quantify the protocol sensitivity of the
repose-angle measurement (moving-pile vs settled-pile).

Run::

    PYTHONPATH=src python3 \
        benchmarks/DEM-CLUMP-REPOSE-ASPECT-R2/run_round1_compare.py \
        --out artifacts/DEM-CLUMP-REPOSE-ASPECT-R2
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tensordem.particle.clump import (  # noqa: E402
    ellipsoid_clump,
    single_sphere,
)
from tensordem.particle.clump_dem import (  # noqa: E402
    lattice_packing,
    lifted_box_repose,
)
from tensordem.contact.clump_contact import ContactParams  # noqa: E402
from run_verify import (  # noqa: E402
    DENSITY, BASE_RADIUS, AR_LIST, SEEDS, MU_ROLL, TARGET_VOLUME,
    BOX_CX, BOX_CY, BOX_CW, SPACING_FACTOR,
    particle_extent, box_for, make_particle,
)

#: round-1 protocol (fixed tail, no quiescence gate)
#: ``lift_steps`` is computed per-case (wall must clear the settled bed)
PROTOCOL_R1 = dict(
    settle_steps=800,
    tail_steps=1200,
    dt=5e-5,
    lift_speed=0.30,
)


def fill_particles(particle, fill_height, box_half_x, slab_half_y) -> int:
    pos, _ = lattice_packing(
        particle,
        (-box_half_x, -slab_half_y, 0.0),
        (box_half_x, slab_half_y, fill_height),
        spacing=SPACING_FACTOR * particle_extent(particle),
        jitter=2e-5,
    )
    return len(pos)


def matched_fill_height(particle, box_half_x, slab_half_y, wall_height,
                        *, lo=0.010, hi=0.30, tol=0.02, iters=22) -> dict:
    def volume(h):
        return fill_particles(particle, h, box_half_x, slab_half_y) * particle.volume

    v_lo, v_hi = volume(lo), volume(hi)
    if not (v_lo <= TARGET_VOLUME <= v_hi):
        return {"fill_height": None, "n_particles": 0, "solid_volume": 0.0,
                "rel_err": float("inf"), "out_of_range": True}
    h = 0.5 * (lo + hi)
    for _ in range(int(iters)):
        h = 0.5 * (lo + hi)
        v = volume(h)
        if abs(v - TARGET_VOLUME) <= tol * TARGET_VOLUME:
            break
        if v < TARGET_VOLUME:
            lo = h
        else:
            hi = h
    v = volume(h)
    return {"fill_height": float(h),
            "n_particles": int(fill_particles(particle, h, box_half_x, slab_half_y)),
            "solid_volume": float(v),
            "rel_err": float(abs(v - TARGET_VOLUME) / TARGET_VOLUME),
            "target_volume": float(TARGET_VOLUME), "out_of_range": False}


def run_heap_r1(ar: float, seed: int) -> dict:
    p = make_particle(ar)
    box = box_for(p)
    fill = matched_fill_height(p, box["box_half_x"], box["slab_half_y"],
                               box["wall_height"])
    if fill["out_of_range"]:
        return {"aspect_ratio_param": ar, "seed": seed, "protocol": "round1-fixed-tail",
                "angle_profile_deg": None, "quiesced": False, "n_particles": 0,
                "fill_height": None, "wall_seconds": 0.0,
                "fail_stage": "fill_out_of_range"}
    h = fill["fill_height"]
    distance = h + 0.006
    lift_steps = int(math.ceil(distance / (0.30 * 5e-5)))
    t0 = time.time()
    res = lifted_box_repose(
        lambda: make_particle(ar), seed=seed,
        params=ContactParams(mu_roll=MU_ROLL, rolling_model="coulomb",
                             rolling_lever="com"),
        box_half_x=box["box_half_x"], slab_half_y=box["slab_half_y"],
        fill_height=h, wall_height=box["wall_height"],
        **PROTOCOL_R1, lift_steps=lift_steps,
    )
    m = res["measurement"]
    return {
        "aspect_ratio_param": ar,
        "seed": seed,
        "protocol": "round1-fixed-tail",
        "angle_profile_deg": (float(m["angle_profile_deg"])
                              if np.isfinite(m.get("angle_profile_deg", np.nan))
                              else None),
        "quiesced": bool(res.get("quiesced", False)),
        "n_particles": int(res["n_particles"]),
        "fill_height": float(h),
        "solid_volume": float(res["solid_volume"]),
        "steps": int(res["steps"]),
        "tail_steps_used": int(1200),
        "tail_mean_speed": float(res["tail_spread"]["mean_speed"]),
        "wall_seconds": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="artifacts/DEM-CLUMP-REPOSE-ASPECT-R2")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = [(ar, s) for ar in AR_LIST for s in SEEDS]
    t0 = time.time()
    if args.jobs > 1 and len(cases) > 1:
        with mp.Pool(args.jobs) as pool:
            rows = pool.starmap(run_heap_r1, cases)
    else:
        rows = [run_heap_r1(ar, s) for ar, s in cases]

    by_ar = {}
    for r in rows:
        by_ar.setdefault(r["aspect_ratio_param"], []).append(r)
    agg = {}
    for ar, rs in by_ar.items():
        vals = [r["angle_profile_deg"] for r in rs
                if r["angle_profile_deg"] is not None]
        agg[f"{ar:.1f}"] = {
            "mean_deg": float(np.mean(vals)) if vals else None,
            "std_deg": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "per_seed": {r["seed"]: r["angle_profile_deg"] for r in rs},
            "n_measurable": len(vals),
        }

    payload = {
        "mission_id": 31685,
        "task_key": "bench-dem-clump-angle-of-repose-verify-r2",
        "leg": "round1-fixed-tail protocol comparison",
        "rows": rows,
        "aggregate": agg,
        "wall_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "round1_compare.json").write_text(json.dumps(payload, indent=2))
    print(json.dumps(agg, indent=2))


if __name__ == "__main__":
    main()
