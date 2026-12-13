#!/usr/bin/env python3
"""CASE-DEM-CLUMP-REPOSE (R1): dumbbell clump repose angle vs literature band.

Gravity-deposition pour of 2-sphere dumbbell clumps (R=1 mm, rho=2500 kg/m3)
onto a rough plane (mu=0.5), with rolling friction mu_r=0.3; the settled pile's
angle of repose is measured and compared against the literature band:

* clump (dumbbell)  -> 30 deg (Ai et al. 2011, Powder Technol. 213:1-9),
  tolerance rel 20% -> [24, 36] deg;
* sphere baseline   -> 22 deg (Luding 2008, Granular Matter 10:311).

Reuses the existing TensorDEM clump engine (:class:`tensordem.particle.clump_dem.ClumpDEM`
+ :func:`~tensordem.particle.clump_dem.measure_repose_angle`); the pour protocol
(release block at H=0.1 m above a rough floor, quiescence-gated settle) is
composed here from the engine primitives -- no new solver code.

One-command reproduction::

    PYTHONPATH=src python3 benchmarks/CASE-DEM-CLUMP-REPOSE/run.py \
        --shape both --n 5000 --seeds 0,1 \
        --out artifacts/CASE-DEM-CLUMP-REPOSE

Every number in the report is read back from ``results.json`` / ``verdict.json``
written by this script (no hand-typed values).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tensordem.particle.clump import (  # noqa: E402
    ClumpParticle,
    SphereMember,
    single_sphere,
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

# ---------------------------------------------------------------------------
# Case spec (machine-inserted, see case.json)
# ---------------------------------------------------------------------------
R = 1.0e-3                # m, member sphere radius
RHO = 2500.0              # kg/m3
N_TARGET = 5000           # target particle count
H_POUR = 0.1              # m, release height above the floor
MU = 0.5                  # static (sliding) friction
MU_ROLL = 0.3             # rolling friction
G = 9.81                  # m/s2
# R2 fix (m31746): the default linear contact stiffness kn=150 N/m is
# calibrated for cm-scale grains; for the R=1 mm / rho=2500 kg/m3 case it gives
# impact penetration ~26% of R and pile-bottom penetration ~170% of R (5000
# particles) -- a "squishy" pile that suppresses the clump shape effect.  We
# use kn=1e4 N/m (impact penetration ~3% of R, pile-bottom ~2.6% of R), the
# same order as the repo's other 1-mm clump benchmarks (e.g. clump_shape_verification).
KN = 1.0e4                # N/m, normal contact stiffness (R2)
DT = 7.0e-6               # s, integration step (~0.05 * contact period at kn=1e4)
Q_TOL = 0.01              # m/s, quiescence gate (mean body speed)
FLOOR_HALF = 0.10         # m, floor half-extent (contains the spread pile)
SETTLE_CHUNK = 1000       # steps per quiescence probe
MIN_TAIL = 2000           # minimum settle steps before accepting quiescence
MAX_STEPS = 100000        # give-up cap (dt is 7x smaller than R1, so more steps)

REF = {
    "repose_angle_clump_deg": 30.0,    # Ai et al. 2011 (clump band 25-35)
    "repose_angle_sphere_deg": 22.0,   # Luding 2008 (glass-bead baseline)
}
TOL = {"rel_tol": 0.2, "quantity": "repose_angle_clump"}


def make_dumbbell() -> ClumpParticle:
    """2-sphere dumbbell, touching members, R=1 mm, rho=2500."""
    return ClumpParticle(
        (SphereMember(np.array([-R, 0.0, 0.0]), R),
         SphereMember(np.array([+R, 0.0, 0.0]), R)),
        density=RHO, name="dumbbell",
    )


def make_sphere() -> ClumpParticle:
    """Spherical baseline (single member, same R and rho)."""
    return single_sphere(R, RHO, name="sphere")


def iso_spacing(particle: ClumpParticle) -> float:
    """Isotropic lattice spacing safe for random orientations (no t=0 overlap)."""
    return 1.02 * 2.0 * particle.bounding_radius


def release_count(particle, box_half: float, seed: int) -> int:
    """Number of particles the lattice puts in a cubic release box (no sim)."""
    rng = np.random.default_rng(seed)
    pos, _ = lattice_packing(
        particle,
        (-box_half, -box_half, H_POUR - box_half),
        (box_half, box_half, H_POUR + box_half),
        spacing=(iso_spacing(particle),) * 3,
        jitter=2e-5, rng=rng,
    )
    return len(pos)


def release_box_for(particle, n_target: int, *, lo=0.005, hi=0.12,
                    tol=0.05, iters=24, seed=0) -> dict:
    """Bisect the cubic release-box half-size to hit ``n_target`` particles."""
    def count(s):
        return release_count(particle, s, seed)

    n_lo, n_hi = count(lo), count(hi)
    if not (n_lo <= n_target <= n_hi):
        return {"box_half": None, "n_particles": 0, "rel_err": float("inf"),
                "out_of_range": True, "n_lo": n_lo, "n_hi": n_hi}
    s = 0.5 * (lo + hi)
    for _ in range(int(iters)):
        s = 0.5 * (lo + hi)
        n = count(s)
        if abs(n - n_target) <= tol * n_target:
            break
        if n < n_target:
            lo = s
        else:
            hi = s
    n = count(s)
    return {"box_half": float(s), "n_particles": int(n),
            "rel_err": float(abs(n - n_target) / n_target),
            "target": int(n_target), "out_of_range": False}


def run_pour(shape: str, seed: int, *, n_target: int = N_TARGET,
             max_steps: int = MAX_STEPS, quick: bool = False,
             save_positions: bool = False) -> dict:
    """Gravity-deposition pour + quiescence-gated settle + repose measurement."""
    factory = make_dumbbell if shape == "dumbbell" else make_sphere
    p0 = factory()
    if quick:
        n_target = min(n_target, 300)
        max_steps = min(max_steps, 4000)
    fill = release_box_for(p0, n_target, seed=seed)
    if fill["out_of_range"]:
        return {"shape": shape, "seed": seed, "angle_profile_deg": None,
                "angle_hull_deg": None, "quiesced": False, "n_particles": 0,
                "fail_stage": "release_out_of_range",
                "failure_reason": "target count outside the achievable range "
                                  "of the release box"}
    box_half = fill["box_half"]
    rng = np.random.default_rng(seed)
    pos, _ = lattice_packing(
        p0,
        (-box_half, -box_half, H_POUR - box_half),
        (box_half, box_half, H_POUR + box_half),
        spacing=(iso_spacing(p0),) * 3,
        jitter=2e-5, rng=rng,
    )
    n = len(pos)
    quats = random_quaternions(n, rng)
    particles = [factory() for _ in range(n)]
    floor = BoxObstacle(
        center=(0.0, 0.0, -0.001),
        half=(FLOOR_HALF, FLOOR_HALF, 0.001),
        mu=MU, name="floor",
    )
    params = ContactParams(kn=KN, mu=MU, mu_roll=MU_ROLL,
                           rolling_model="coulomb", rolling_lever="com")
    sim = ClumpDEM(particles, pos, quats, obstacles=[floor],
                   params=params, dt=DT)
    t0 = time.time()
    # ---- pour: let the block fall and collapse --------------------------- #
    pour_steps = int(0.20 / DT) if not quick else int(0.05 / DT)  # ~0.2 s free fall (quick: 0.05 s)
    sim.run(pour_steps)
    # ---- settle: quiescence-gated ---------------------------------------- #
    quiesced = False
    tail_steps = 0
    vs = sim.velocity_spread()
    while sim.step_count < max_steps:
        sim.run(SETTLE_CHUNK)
        tail_steps += SETTLE_CHUNK
        vs = sim.velocity_spread()
        if tail_steps >= MIN_TAIL and vs["mean_speed"] < Q_TOL:
            quiesced = True
            break
    m = measure_repose_angle(sim.pos)
    wall_s = round(time.time() - t0, 1)
    out = {
        "shape": shape, "seed": seed, "n_particles": int(n),
        "n_members": int(sim.n_members),
        "box_half_m": float(box_half),
        "release_height_m": float(H_POUR),
        "pour_steps": int(pour_steps),
        "tail_steps": int(tail_steps),
        "total_steps": int(sim.step_count),
        "quiesced": bool(quiesced),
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
        "hull_consistency_deg": (float(m["hull_consistency_deg"])
                                 if np.isfinite(m.get("hull_consistency_deg", np.nan))
                                 else None),
        "wall_seconds": wall_s,
        "dt": float(DT), "kn": float(KN),
        "mu": float(MU), "mu_roll": float(MU_ROLL),
        "rolling_model": "coulomb", "rolling_lever": "com",
    }
    if save_positions:
        out["positions"] = sim.pos.tolist()
    return out


def rel_error(got: float, ref: float) -> float:
    return abs(got - ref) / abs(ref) if ref else float("nan")


def verdict(rows: list[dict]) -> dict:
    """PASS/FAIL: clump repose angle within rel_tol of the 30 deg reference."""
    clump_rows = [r for r in rows if r["shape"] == "dumbbell"
                  and r["angle_profile_deg"] is not None]
    sphere_rows = [r for r in rows if r["shape"] == "sphere"
                   and r["angle_profile_deg"] is not None]
    checks = {}
    if clump_rows:
        got = float(np.mean([r["angle_profile_deg"] for r in clump_rows]))
        ref = REF["repose_angle_clump_deg"]
        err = rel_error(got, ref)
        checks["repose_angle_clump"] = {
            "got_deg": got, "ref_deg": ref, "rel_error": err,
            "pass": err <= TOL["rel_tol"],
            "tolerance": TOL["rel_tol"],
            "n_runs": len(clump_rows),
            "per_run": [r["angle_profile_deg"] for r in clump_rows],
        }
    else:
        checks["repose_angle_clump"] = {"got_deg": None, "ref_deg": None,
                                        "rel_error": None, "pass": False,
                                        "reason": "no measurable clump run"}
    if sphere_rows:
        got = float(np.mean([r["angle_profile_deg"] for r in sphere_rows]))
        ref = REF["repose_angle_sphere_deg"]
        err = rel_error(got, ref)
        checks["repose_angle_sphere_baseline"] = {
            "got_deg": got, "ref_deg": ref, "rel_error": err,
            "pass": err <= TOL["rel_tol"],   # context only (tolerance is on clump)
            "tolerance": TOL["rel_tol"],
            "n_runs": len(sphere_rows),
            "per_run": [r["angle_profile_deg"] for r in sphere_rows],
        }
    else:
        checks["repose_angle_sphere_baseline"] = {"got_deg": None, "ref_deg": None,
                                                  "rel_error": None, "pass": False,
                                                  "reason": "no measurable sphere run"}
    all_pass = all(c["pass"] for c in checks.values())
    return {
        "verdict": "PASS" if all_pass else "FAIL",
        "checks": checks,
        "criterion": ("clump repose angle within rel_tol=0.2 of the 30 deg "
                      "reference (Ai et al. 2011); sphere baseline reported "
                      "for context"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", choices=["dumbbell", "sphere", "both"],
                    default="both")
    ap.add_argument("--n", type=int, default=N_TARGET)
    ap.add_argument("--seeds", type=str, default="0",
                    help="comma-separated seed list")
    ap.add_argument("--out", default="artifacts/CASE-DEM-CLUMP-REPOSE")
    ap.add_argument("--quick", action="store_true",
                    help="reduced particle count/steps (local smoke test)")
    ap.add_argument("--save-positions", action="store_true",
                    help="save final positions as .npz for the field figure")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    shapes = ["dumbbell", "sphere"] if args.shape == "both" else [args.shape]

    rows = []
    for shape in shapes:
        for seed in seeds:
            print(f"[{time.strftime('%H:%M:%S')}] {shape} seed={seed} ...",
                  flush=True)
            rows.append(run_pour(shape, seed, n_target=args.n,
                                 quick=args.quick,
                                 save_positions=args.save_positions))
            print(f"  -> {rows[-1]['angle_profile_deg']} deg "
                  f"(quiesced={rows[-1]['quiesced']}, "
                  f"n={rows[-1]['n_particles']}, "
                  f"steps={rows[-1]['total_steps']}, "
                  f"{rows[-1]['wall_seconds']}s)", flush=True)

    v = verdict(rows)
    payload = {
        "mission_id": 31746,
        "task_key": "bench-dem-clump-repose-verify-r2",
        "round": 2,
        "case": "CASE-DEM-CLUMP-REPOSE",
        "protocol": "gravity deposition pour (release block at H=0.1 m, "
                    "quiescence-gated settle, coulomb/com rolling)",
        "params": {
            "member_radius_m": R, "density_kg_m3": RHO,
            "n_target": args.n, "pour_height_m": H_POUR,
            "static_friction": MU, "rolling_friction": MU_ROLL,
            "dt_s": DT, "quiescence_mean_speed_m_s": Q_TOL,
            "max_steps": MAX_STEPS, "floor_half_m": FLOOR_HALF,
            "rolling_model": "coulomb", "rolling_lever": "com",
        },
        "rows": rows,
        "verdict": v,
        "wall_seconds": round(sum(r["wall_seconds"] for r in rows), 1),
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2))
    (out_dir / "verdict.json").write_text(json.dumps(v, indent=2))
    print(json.dumps(v, indent=2))


if __name__ == "__main__":
    main()
