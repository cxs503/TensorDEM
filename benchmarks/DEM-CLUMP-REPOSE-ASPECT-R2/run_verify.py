#!/usr/bin/env python3
"""M108.3 (r2): Clump repose angle vs aspect ratio — first validation.

Reproduce the DEM-CLUMP-REPOSE-ASPECT case (m31140 design) with the round-3
restart protocol (box scales with the particle outer extent, quiescence-gated
tail, static-Coulomb + COM-lever rolling branch) and compare the measured
sphere / AR1.5 clump repose angles against the literature band 22-35 deg
(reference: sphere 23.5 deg, AR1.5 ~28 deg).

Criterion (task): 落点入文献带即 PASS — every measured angle must land inside
the 22-35 deg band for the case to pass.

Run (single case, shardable)::

    PYTHONPATH=src python benchmarks/DEM-CLUMP-REPOSE-ASPECT-R2/run_verify.py \
        --case ar=1.0,seed=0 --out artifacts/DEM-CLUMP-REPOSE-ASPECT-R2

Run (full grid)::

    PYTHONPATH=src python benchmarks/DEM-CLUMP-REPOSE-ASPECT-R2/run_verify.py \
        --all --jobs 4 --out artifacts/DEM-CLUMP-REPOSE-ASPECT-R2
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

# ---------------------------------------------------------------------------
# Case spec (from the m31140 design + round-3 restart)
# ---------------------------------------------------------------------------
DENSITY = 2500.0
BASE_RADIUS = 0.0012          # transverse semi-axis b [m]
AR_LIST = (1.0, 1.5)          # sphere baseline + AR1.5 prolate clump
SEEDS = (0, 1, 2)
MU_ROLL = 0.3                 # Wensrich-Katterfeld fixed value
Q_TOL = 0.01                  # m/s, quiescence gate
SPACING_FACTOR = 1.02         # non-overlapping lattice
MAX_TAIL = 20000              # give-up at 20000 tail steps
TARGET_VOLUME = 4.690e-6      # round-1/2 sphere fill solid volume [m^3]

#: box scaling (round-3 restart rule: h <= 0.6 * wall_height)
BOX_CX = 5.0
BOX_CY = 2.083
BOX_CW = 50.0

#: literature band (task reference)
LIT_BAND = (22.0, 35.0)       # deg
REF = {
    "sphere_repose_deg": 23.5,
    "clump_repose_deg_AR1.5": 28.0,
}


def particle_extent(particle) -> np.ndarray:
    """Outer extent ``(2a, 2b, 2b)`` of the particle (member bounding box)."""
    c = particle.local_centers
    r = particle.radii
    return (c + r[:, None]).max(axis=0) - (c - r[:, None]).min(axis=0)


def box_for(particle) -> dict:
    """Box that scales with the particle outer extent (round-3 restart rule)."""
    ext = particle_extent(particle)
    return {
        "box_half_x": float(BOX_CX * ext[0]),
        "slab_half_y": float(BOX_CY * ext[1]),
        "wall_height": float(BOX_CW * ext[2]),
    }


def fill_particles(particle, fill_height, box_half_x, slab_half_y) -> int:
    """Number of particles the lattice puts in the box (no simulation)."""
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
    """Bisect the fill height until ``n * V_particle == target_volume``."""
    def volume(h):
        return fill_particles(particle, h, box_half_x, slab_half_y) * particle.volume

    v_lo, v_hi = volume(lo), volume(hi)
    if not (v_lo <= TARGET_VOLUME <= v_hi):
        return {
            "fill_height": None, "n_particles": 0, "solid_volume": 0.0,
            "rel_err": float("inf"), "out_of_range": True,
        }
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
    return {
        "fill_height": float(h),
        "n_particles": int(fill_particles(particle, h, box_half_x, slab_half_y)),
        "solid_volume": float(v),
        "rel_err": float(abs(v - TARGET_VOLUME) / TARGET_VOLUME),
        "target_volume": float(TARGET_VOLUME),
        "out_of_range": False,
    }


def make_particle(ar: float):
    """Particle factory for the (aspect ratio) grid."""
    if abs(ar - 1.0) < 1e-12:
        return single_sphere(BASE_RADIUS, DENSITY, name="sphere")
    n = max(3, int(round(2.0 * ar)))
    return ellipsoid_clump(
        ar * BASE_RADIUS, BASE_RADIUS,
        n_spheres=n, density=DENSITY, name=f"clump-AR{ar:.1f}",
    )


def params_for() -> ContactParams:
    """Round-2 candidate: static Coulomb branch + shape-aware COM lever."""
    return ContactParams(mu_roll=MU_ROLL, rolling_model="coulomb",
                         rolling_lever="com")


def run_heap(ar: float, seed: int) -> dict:
    """Run one lifted-box repose heap and return the measurement."""
    p = make_particle(ar)
    box = box_for(p)
    fill = matched_fill_height(p, box["box_half_x"], box["slab_half_y"],
                               box["wall_height"])
    if fill["out_of_range"]:
        return {
            "aspect_ratio_param": ar, "seed": seed,
            "angle_profile_deg": None, "angle_hull_deg": None,
            "quiesced": False, "n_particles": 0, "fill_height": None,
            "solid_volume": 0.0, "mass": 0.0, "volume_rel_err": float("inf"),
            "wall_seconds": 0.0, "fail_stage": "fill_out_of_range",
            "failure_reason": "mass-matched target volume outside the "
                              "achievable range of this box",
        }
    h = fill["fill_height"]
    # lift steps: raise the lateral walls clear of the settled bed
    distance = h + 0.006
    lift_steps = int(math.ceil(distance / (0.30 * 5e-5)))
    t0 = time.time()
    res = kw = lifted_box_repose(
        lambda: make_particle(ar), seed=seed, params=params_for(),
        box_half_x=box["box_half_x"], slab_half_y=box["slab_half_y"],
        fill_height=h, wall_height=box["wall_height"],
        settle_steps=800, lift_steps=lift_steps, tail_steps=MAX_TAIL,
        min_tail_steps=1500, max_tail_steps=MAX_TAIL,
        quiescence_mean_speed=Q_TOL, probe_every=300,
    )
    m = res["measurement"]
    return {
        "aspect_ratio_param": ar,
        "seed": seed,
        "angle_profile_deg": (float(m["angle_profile_deg"])
                              if np.isfinite(m.get("angle_profile_deg", np.nan))
                              else None),
        "angle_hull_deg": (float(m["angle_hull_deg"])
                           if np.isfinite(m.get("angle_hull_deg", np.nan))
                           else None),
        "peak_height": float(m.get("peak_height", np.nan)),
        "max_radius": float(m.get("max_radius", np.nan)),
        "flank_points": int(m.get("flank_points", 0)),
        "quiesced": bool(res.get("quiesced", False)),
        "n_particles": int(res["n_particles"]),
        "n_members": int(res["n_members"]),
        "solid_volume": float(res["solid_volume"]),
        "mass": float(res["mass"]),
        "fill_height": float(h),
        "volume_rel_err": float(fill["rel_err"]),
        "steps": int(res["steps"]),
        "tail_steps_used": int(res.get("tail_steps_used", 0)),
        "tail_mean_speed": float(res["tail_spread"]["mean_speed"]),
        "rolling_saturation_model": str(res["rolling_saturation"].get("model")),
        "rolling_saturation_median": float(res["rolling_saturation"]["median"]),
        "wall_seconds": round(time.time() - t0, 1),
    }


def aggregate(rows: list[dict]) -> dict:
    """Per-aspect-ratio means over the seeds (quiesced-only for angles)."""
    by_ar = {}
    for r in rows:
        by_ar.setdefault(r["aspect_ratio_param"], []).append(r)
    out = {}
    for ar, rs in by_ar.items():
        vals = [r["angle_profile_deg"] for r in rs
                if r["angle_profile_deg"] is not None and r["quiesced"]]
        out[f"{ar:.1f}"] = {
            "mean_deg": float(np.mean(vals)) if vals else None,
            "std_deg": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "per_seed": {r["seed"]: r["angle_profile_deg"] for r in rs},
            "quiesced": {r["seed"]: r["quiesced"] for r in rs},
            "n_measurable": len(vals),
            "n_runs": len(rs),
        }
    return out


def verdict(agg: dict) -> dict:
    """Task criterion: every measured angle must land in the 22-35 deg band."""
    checks = {}
    for ar in AR_LIST:
        key = f"{ar:.1f}"
        a = agg.get(key, {})
        mean = a.get("mean_deg")
        if mean is None:
            checks[key] = {
                "mean_deg": None, "in_band": False, "pass": False,
                "reason": "no quiesced measurement",
            }
        else:
            in_band = LIT_BAND[0] <= mean <= LIT_BAND[1]
            ref = REF["sphere_repose_deg"] if ar == 1.0 else REF["clump_repose_deg_AR1.5"]
            rel_err = abs(mean - ref) / ref if ref else float("nan")
            checks[key] = {
                "mean_deg": mean,
                "ref_deg": ref,
                "rel_err": rel_err,
                "in_band": in_band,
                "pass": in_band,
                "band": list(LIT_BAND),
            }
    all_pass = all(c["pass"] for c in checks.values())
    return {
        "verdict": "PASS" if all_pass else "FAIL",
        "checks": checks,
        "band": list(LIT_BAND),
        "criterion": "every measured angle lands in the 22-35 deg literature band",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default=None, help="ar=1.0,seed=0")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="artifacts/DEM-CLUMP-REPOSE-ASPECT-R2")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.case:
        spec = dict(kv.split("=") for kv in args.case.split(","))
        ar = float(spec["ar"])
        seed = int(spec["seed"])
        row = run_heap(ar, seed)
        (out_dir / f"case_ar{ar:.1f}_seed{seed}.json").write_text(
            json.dumps(row, indent=2))
        print(json.dumps(row, indent=2))
        return

    # full grid
    cases = [(ar, s) for ar in AR_LIST for s in SEEDS]
    t0 = time.time()
    if args.jobs > 1 and len(cases) > 1:
        with mp.Pool(args.jobs) as pool:
            rows = pool.starmap(run_heap, cases)
    else:
        rows = [run_heap(ar, s) for ar, s in cases]
    agg = aggregate(rows)
    v = verdict(agg)
    payload = {
        "mission_id": 31685,
        "task_key": "bench-dem-clump-angle-of-repose-verify-r2",
        "protocol": "round-3 restart (box scales with particle extent, "
                    "quiescence-gated, coulomb/com rolling)",
        "params": {
            "density_kg_m3": DENSITY,
            "base_radius_m": BASE_RADIUS,
            "mu_roll": MU_ROLL,
            "quiescence_mean_speed_m_s": Q_TOL,
            "max_tail_steps": MAX_TAIL,
            "target_volume_m3": TARGET_VOLUME,
            "aspect_ratios": list(AR_LIST),
            "seeds": list(SEEDS),
        },
        "rows": rows,
        "aggregate": agg,
        "verdict": v,
        "wall_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2))
    (out_dir / "verdict.json").write_text(json.dumps(v, indent=2))
    print(json.dumps(v, indent=2))


if __name__ == "__main__":
    main()
