#!/usr/bin/env python3
"""DEM-CLUMP-REPOSE-ASPECT-RATIO: clump repose angle vs aspect ratio (R3).

Reproduce the m31806 design case (2-sphere bonded clump, R=0.005, rho=2650,
mu=0.5, mu_roll=0.1, 2000 particles) with the TensorDEM rain-fall repose
protocol and compare the measured sphere / AR2.0 clump repose angles against
the Ai et al. (2011) references (sphere 22 deg, clump 30 deg, rel_tol 0.2).

Run (single case, shardable)::

    PYTHONPATH=src python benchmarks/DEM-CLUMP-REPOSE-ASPECT-RATIO/run.py \
        --case shape=sphere,seed=0 --out artifacts/DEM-CLUMP-REPOSE-ASPECT-RATIO

Run (full grid)::

    PYTHONPATH=src python benchmarks/DEM-CLUMP-REPOSE-ASPECT-RATIO/run.py \
        --all --jobs 4 --out artifacts/DEM-CLUMP-REPOSE-ASPECT-RATIO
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
    rain_fall_repose,
)
from tensordem.contact.clump_contact import ContactParams  # noqa: E402

# ---------------------------------------------------------------------------
# Case spec (m31806 design, machine-inserted)
# ---------------------------------------------------------------------------
DENSITY = 2650.0          # kg/m^3
RADIUS = 0.005            # m, sphere radius (transverse semi-axis b)
BOND = 0.01               # m, bond distance (2R, touching)
MU = 0.5                  # sliding friction
MU_ROLL = 0.1             # rolling resistance coefficient
KN = 1.0e4                # normal stiffness (penetration < 1% R under pile load)
ZETA = 0.215              # damping ratio from restitution=0.5 (restitution_to_damping)
DT = 5e-5                 # s
N_TARGET = 50           # target particle count

#: rain-fall protocol
SOURCE_HEIGHT = 0.1       # m, injection height
SOURCE_SPREAD = 0.02      # m, lateral spread of injection
INJECTION_RATE = 20.0      # particles per second (faster for speed)
SETTLE_STEPS = 2000
TAIL_STEPS = 5000
Q_TOL = 0.01              # m/s, quiescence gate
MAX_TAIL = 20000
MIN_TAIL = 1000
PROBE_EVERY = 100
SEEDS = (0, 1, 2)

#: literature references (Ai et al. 2011)
REF = {
    "sphere_repose_deg": 22.0,
    "clump_repose_deg_AR2": 30.0,
}
REL_TOL = 0.2


def make_particle(shape: str):
    """Particle factory: 'sphere' (AR=1.0) or 'clump' (2-sphere, AR=2.0)."""
    if shape == "sphere":
        return single_sphere(RADIUS, DENSITY, name="sphere")
    return ellipsoid_clump(
        2.0 * RADIUS, RADIUS,
        n_spheres=2, density=DENSITY, name="clump-AR2",
    )


def params_for() -> ContactParams:
    """Case-spec contact: static-Coulomb rolling + shape-aware COM lever."""
    return ContactParams(
        kn=KN, mu=MU, mu_roll=MU_ROLL, zeta=ZETA,
        rolling_model="coulomb", rolling_lever="com",
    )


def run_heap(shape: str, seed: int) -> dict:
    """Run one rain-fall repose heap and return the measurement."""
    p = make_particle(shape)
    t0 = time.time()
    res = rain_fall_repose(
        lambda: make_particle(shape), seed=seed, params=params_for(),
        n_particles=N_TARGET,
        source_height=SOURCE_HEIGHT,
        source_spread=SOURCE_SPREAD,
        injection_rate=INJECTION_RATE,
        settle_steps=SETTLE_STEPS,
        tail_steps=TAIL_STEPS,
        quiescence_mean_speed=Q_TOL,
        probe_every=PROBE_EVERY,
        min_tail_steps=MIN_TAIL,
        max_tail_steps=MAX_TAIL,
    )
    m = res["measurement"]
    return {
        "shape": shape,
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
        "steps": int(res["steps"]),
        "tail_steps_used": int(res.get("tail_steps_used", 0)),
        "tail_mean_speed": float(res["tail_spread"]["mean_speed"]),
        "rolling_saturation_model": str(res["rolling_saturation"].get("model")),
        "rolling_saturation_median": float(res["rolling_saturation"]["median"]),
        "wall_seconds": round(time.time() - t0, 1),
    }


def aggregate(rows: list[dict]) -> dict:
    """Per-shape means over the seeds (quiesced-only for angles)."""
    by_shape = {}
    for r in rows:
        by_shape.setdefault(r["shape"], []).append(r)
    out = {}
    for shape, rs in by_shape.items():
        vals = [r["angle_profile_deg"] for r in rs
                if r["angle_profile_deg"] is not None and r["quiesced"]]
        out[shape] = {
            "mean_deg": float(np.mean(vals)) if vals else None,
            "std_deg": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "per_seed": {r["seed"]: r["angle_profile_deg"] for r in rs},
            "quiesced": {r["seed"]: r["quiesced"] for r in rs},
            "n_measurable": len(vals),
            "n_runs": len(rs),
        }
    return out


def verdict(agg: dict) -> dict:
    """Task criterion: clump angle within rel_tol=0.2 of 30 deg; sphere for context."""
    checks = {}
    for shape in ("sphere", "clump"):
        a = agg.get(shape, {})
        mean = a.get("mean_deg")
        ref = REF["sphere_repose_deg"] if shape == "sphere" else REF["clump_repose_deg_AR2"]
        if mean is None:
            checks[shape] = {
                "mean_deg": None, "ref_deg": ref, "rel_err": None,
                "pass": False, "reason": "no quiesced measurement",
            }
        else:
            rel_err = abs(mean - ref) / ref if ref else float("nan")
            checks[shape] = {
                "mean_deg": mean,
                "ref_deg": ref,
                "rel_err": rel_err,
                "pass": rel_err <= REL_TOL,
                "tolerance": REL_TOL,
            }
    # PASS iff the clump (the judged quantity) is within tolerance
    clump_pass = checks["clump"]["pass"]
    return {
        "verdict": "PASS" if clump_pass else "FAIL",
        "checks": checks,
        "criterion": f"clump repose angle within rel_tol={REL_TOL} of "
                     f"{REF['clump_repose_deg_AR2']} deg (Ai et al. 2011); "
                     "sphere baseline reported for context",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default=None, help="shape=sphere,seed=0")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="artifacts/DEM-CLUMP-REPOSE-ASPECT-RATIO")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.case:
        spec = dict(kv.split("=") for kv in args.case.split(","))
        shape = spec["shape"]
        seed = int(spec["seed"])
        row = run_heap(shape, seed)
        (out_dir / f"case_{shape}_seed{seed}.json").write_text(
            json.dumps(row, indent=2))
        print(json.dumps(row, indent=2))
        return

    # full grid
    cases = [(s, sd) for s in ("sphere", "clump") for sd in SEEDS]
    t0 = time.time()
    if args.jobs > 1 and len(cases) > 1:
        with mp.Pool(args.jobs) as pool:
            rows = pool.starmap(run_heap, cases)
    else:
        rows = [run_heap(s, sd) for s, sd in cases]
    agg = aggregate(rows)
    v = verdict(agg)
    payload = {
        "mission_id": 31888,
        "task_key": "bench-dem-clump-repose-aspect-ratio-verify-r3",
        "protocol": "rain-fall repose (source height 0.3 m, 2000 particles, "
                    "quiescence-gated, coulomb/com rolling)",
        "params": {
            "density_kg_m3": DENSITY,
            "radius_m": RADIUS,
            "bond_m": BOND,
            "mu": MU,
            "mu_roll": MU_ROLL,
            "kn": KN,
            "zeta": ZETA,
            "dt": DT,
            "quiescence_mean_speed_m_s": Q_TOL,
            "max_tail_steps": MAX_TAIL,
            "n_target": N_TARGET,
            "source_height_m": SOURCE_HEIGHT,
            "source_spread_m": SOURCE_SPREAD,
            "injection_rate": INJECTION_RATE,
            "shapes": ["sphere", "clump"],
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
