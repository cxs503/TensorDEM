#!/usr/bin/env python3
"""DEM-CLUMP-REPOSE-BAND-V2: converged dumbbell-clump repose benchmark.

The case is composed from TensorDEM's existing rigid-clump engine.  A
non-overlapping release block is dropped onto a fixed rough floor and the pile
is integrated until a predeclared quiescence gate is met.  The primary quantity
is the upper-envelope repose angle of a >=2000-clump pile.  A same-radius sphere
run provides the shape-effect baseline; a 1000-clump run and a second seed provide
convergence/sensitivity evidence.

One-command reproduction (full evidence set)::

    python benchmarks/DEM-CLUMP-REPOSE-BAND-V2/run.py --all --jobs 4 \
        --out artifacts/DEM-CLUMP-REPOSE-BAND-V2

No solver code is changed by this benchmark.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = Path(__file__).resolve().parent
CASE_PATH = BENCH_DIR / "case.json"
sys.path.insert(0, str(ROOT / "src"))

from tensordem.contact.clump_contact import BoxObstacle, ContactParams  # noqa: E402
from tensordem.particle.clump import (  # noqa: E402
    ClumpParticle,
    SphereMember,
    random_quaternions,
    single_sphere,
)
from tensordem.particle.clump_dem import (  # noqa: E402
    ClumpDEM,
    lattice_packing,
    measure_repose_angle,
)

CASE = json.loads(CASE_PATH.read_text())
MISSION_ID = 33504
ROUND = 2
R = 1.0e-3
RHO = 2500.0
H_POUR = 0.1
MU = 0.5
MU_ROLL = 0.3
KN = 1.0e5
DT = 7.0e-6
G = 9.81
Q_TOL = 0.01
MAX_STEPS = 100000
FLOOR_HALF = 0.12
MIN_TAIL = 2000
PROBE_EVERY = 1000
POUR_TIME = 0.20
REF_CLUMP = 30.0
REF_SPHERE = 22.0
REL_TOL = 0.2
CLUMP_BAND = (25.0, 35.0)


def make_dumbbell() -> ClumpParticle:
    """Two touching member spheres; union length/diameter = 2."""
    return ClumpParticle(
        (
            SphereMember(np.array([-R, 0.0, 0.0]), R),
            SphereMember(np.array([+R, 0.0, 0.0]), R),
        ),
        density=RHO,
        name="dumbbell",
    )


def make_sphere() -> ClumpParticle:
    return single_sphere(R, RHO, name="sphere")


def particle_factory(shape: str):
    return make_dumbbell if shape == "clump" else make_sphere


def isotropic_spacing(particle: ClumpParticle) -> float:
    # Safe for random orientations because it uses the bounding radius.
    return 1.02 * 2.0 * particle.bounding_radius


def release_count(particle: ClumpParticle, box_half: float) -> int:
    pos, _ = lattice_packing(
        particle,
        (-box_half, -box_half, H_POUR - box_half),
        (box_half, box_half, H_POUR + box_half),
        spacing=(isotropic_spacing(particle),) * 3,
        jitter=2.0e-5,
        rng=np.random.default_rng(0),
    )
    return int(len(pos))


def release_box_for(particle: ClumpParticle, n_target: int) -> dict:
    """Smallest cubic release block containing at least ``n_target`` particles."""
    lo = 0.004
    hi = 0.08
    while release_count(particle, hi) < n_target:
        hi *= 1.25
        if hi > 0.30:
            raise RuntimeError("release-box search exceeded 0.30 m half-size")
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        if release_count(particle, mid) >= n_target:
            hi = mid
        else:
            lo = mid
    n = release_count(particle, hi)
    return {
        "box_half_m": float(hi),
        "n_particles": int(n),
        "n_target": int(n_target),
        "count_margin": int(n - n_target),
        "release_bottom_m": float(H_POUR - hi),
    }


def finite_or_none(value: Any) -> Any:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def run_case(shape: str, n_target: int, seed: int, out_dir: str,
             quick: bool = False, save_positions: bool = True,
             max_steps: int = MAX_STEPS, pour_time: float = POUR_TIME,
             dt: float = DT) -> dict:
    """Run one pour/settle case and return a JSON-safe row."""
    factory = particle_factory(shape)
    p0 = factory()
    if quick:
        n_target = min(n_target, 300)
    fill = release_box_for(p0, n_target)
    box_half = fill["box_half_m"]
    rng = np.random.default_rng(seed)
    pos, _ = lattice_packing(
        p0,
        (-box_half, -box_half, H_POUR - box_half),
        (box_half, box_half, H_POUR + box_half),
        spacing=(isotropic_spacing(p0),) * 3,
        jitter=2.0e-5,
        rng=rng,
    )
    n = int(len(pos))
    quats = random_quaternions(n, rng)
    particles = [factory() for _ in range(n)]
    floor = BoxObstacle(
        center=(0.0, 0.0, -0.001),
        half=(FLOOR_HALF, FLOOR_HALF, 0.001),
        mu=MU,
        name="rough_floor",
    )
    params = ContactParams(
        kn=KN,
        mu=MU,
        mu_roll=MU_ROLL,
        zeta=0.3,
        rolling_model="coulomb",
        rolling_lever="com",
    )
    sim = ClumpDEM(
        particles,
        pos,
        quats,
        obstacles=[floor],
        params=params,
        dt=dt,
        gravity=(0.0, 0.0, -G),
    )

    t0 = time.time()
    pour_steps = int((0.05 if quick else pour_time) / dt)
    sim.run(pour_steps)
    max_steps = min(max_steps, 6000) if quick else int(max_steps)
    quiesced = False
    tail_steps = 0
    angle_history: list[dict] = []
    vs = sim.velocity_spread()
    while sim.step_count < max_steps:
        sim.run(PROBE_EVERY)
        tail_steps += PROBE_EVERY
        vs = sim.velocity_spread()
        meas = measure_repose_angle(sim.pos)
        angle_history.append(
            {
                "step": int(sim.step_count),
                "mean_speed_m_s": float(vs["mean_speed"]),
                "max_speed_m_s": float(vs["max_speed"]),
                "angle_profile_deg": finite_or_none(meas["angle_profile_deg"]),
            }
        )
        if (
            tail_steps >= MIN_TAIL
            and vs["mean_speed"] <= Q_TOL
        ):
            quiesced = True
            break

    meas = measure_repose_angle(sim.pos)
    vs = sim.velocity_spread()
    wall_s = time.time() - t0
    pos_finite = bool(np.isfinite(sim.pos).all() and np.isfinite(sim.vel).all())
    min_z = float(sim.pos[:, 2].min())
    max_radius = float(np.linalg.norm(sim.pos[:, :2], axis=1).max())
    stable = bool(
        pos_finite
        and vs["max_speed"] < 5.0
        and min_z > -0.005
        and max_radius < 0.95 * FLOOR_HALF
    )
    row = {
        "shape": shape,
        "seed": int(seed),
        "n_target": int(n_target),
        "n_particles": int(n),
        "n_members": int(sim.n_members),
        "convergence_gate_met": bool(n >= 2000),
        "geometry": {
            "member_radius_m": R,
            "density_kg_m3": RHO,
            "aspect_ratio": float(p0.aspect_ratio),
            "bounding_radius_m": float(p0.bounding_radius),
            "volume_m3": float(p0.volume),
            "mass_kg": float(p0.mass),
        },
        "release": fill,
        "pour_steps": int(pour_steps),
        "tail_steps": int(tail_steps),
        "total_steps": int(sim.step_count),
        "quiesced": bool(quiesced),
        "stable": bool(stable),
        "mean_speed_m_s": float(vs["mean_speed"]),
        "max_speed_m_s": float(vs["max_speed"]),
        "mean_omega_rad_s": float(vs["mean_omega"]),
        "max_omega_rad_s": float(vs["max_omega"]),
        "angle_profile_deg": finite_or_none(meas["angle_profile_deg"]),
        "angle_hull_deg": finite_or_none(meas["angle_hull_deg"]),
        "hull_consistency_deg": finite_or_none(meas["hull_consistency_deg"]),
        "peak_height_m": finite_or_none(meas["peak_height"]),
        "max_radius_m": finite_or_none(meas["max_radius"]),
        "flank_points": int(meas["flank_points"]),
        "min_z_m": min_z,
        "radial_extent_m": max_radius,
        "wall_seconds": round(wall_s, 3),
        "dt_s": dt,
        "kn_N_per_m": KN,
        "mu": MU,
        "mu_roll": MU_ROLL,
        "rolling_model": "coulomb",
        "rolling_lever": "com",
        "angle_history": angle_history,
    }
    if save_positions:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out / f"positions_{shape}_n{n}_seed{seed}.npz",
            positions=sim.pos,
            quaternions=sim.quat,
            velocities=sim.vel,
            omegas=sim.omega,
        )
    return row


def mean_angle(rows: list[dict], shape: str) -> float | None:
    vals = [
        float(r["angle_profile_deg"])
        for r in rows
        if r["shape"] == shape
        and r["angle_profile_deg"] is not None
        and r["quiesced"]
        and r["stable"]
    ]
    return float(np.mean(vals)) if vals else None


def rel_error(got: float | None, ref: float) -> float | None:
    if got is None:
        return None
    return abs(got - ref) / abs(ref)


def build_verdict(rows: list[dict]) -> dict:
    clump_rows = [
        r for r in rows
        if r["shape"] == "clump" and r["n_particles"] >= 2000
    ]
    sphere_rows = [
        r for r in rows
        if r["shape"] == "sphere" and r["n_particles"] >= 2000
    ]
    clump_got = mean_angle(rows, "clump")
    sphere_got = mean_angle(rows, "sphere")
    clump_err = rel_error(clump_got, REF_CLUMP)
    sphere_err = rel_error(sphere_got, REF_SPHERE)
    clump_valid = bool(
        clump_rows
        and all(r["quiesced"] and r["stable"] for r in clump_rows)
        and clump_got is not None
    )
    sphere_valid = bool(
        sphere_rows
        and all(r["quiesced"] and r["stable"] for r in sphere_rows)
        and sphere_got is not None
    )
    clump_pass = bool(
        clump_valid
        and clump_err is not None
        and clump_err <= REL_TOL
        and CLUMP_BAND[0] <= clump_got <= CLUMP_BAND[1]
    )
    shape_pass = bool(
        clump_valid and sphere_valid and clump_got > sphere_got
    )
    checks = {
        "repose_angle_clump": {
            "got_deg": clump_got,
            "ref_deg": REF_CLUMP,
            "rel_error": clump_err,
            "tolerance": REL_TOL,
            "pass": clump_pass,
            "n_runs": len(clump_rows),
            "per_run_deg": [r["angle_profile_deg"] for r in clump_rows],
            "quiesced": [r["quiesced"] for r in clump_rows],
            "stable": [r["stable"] for r in clump_rows],
            "n_particles": [r["n_particles"] for r in clump_rows],
        },
        "repose_angle_sphere_baseline": {
            "got_deg": sphere_got,
            "ref_deg": REF_SPHERE,
            "rel_error": sphere_err,
            "tolerance": REL_TOL,
            "pass": bool(sphere_valid and sphere_err is not None and sphere_err <= REL_TOL),
            "context_only": True,
            "n_runs": len(sphere_rows),
            "per_run_deg": [r["angle_profile_deg"] for r in sphere_rows],
            "quiesced": [r["quiesced"] for r in sphere_rows],
            "stable": [r["stable"] for r in sphere_rows],
            "n_particles": [r["n_particles"] for r in sphere_rows],
        },
        "shape_interlocking": {
            "clump_minus_sphere_deg": (
                float(clump_got - sphere_got)
                if clump_got is not None and sphere_got is not None else None
            ),
            "criterion": "clump repose angle must exceed the same-radius sphere baseline",
            "pass": shape_pass,
        },
        "convergence_gate": {
            "criterion": "primary clump pile must contain >= 2000 clumps and be quiesced/stable",
            "pass": clump_valid,
        },
    }
    passed = bool(clump_pass and shape_pass and clump_valid)
    if passed:
        headline = (
            f"PASS clump repose angle {clump_got:.3f} deg is within the registered "
            f"20% tolerance and exceeds the sphere baseline {sphere_got:.3f} deg."
        )
        fail_stage = None
        failure_reason = None
    else:
        reasons = []
        if not clump_valid:
            fail_stage = "quiescence_or_stability"
            reasons.append("no quiesced/stable >=2000-clump measurement")
        elif not clump_pass:
            fail_stage = "repose_angle_tolerance"
            reasons.append(
                f"clump angle {clump_got:.3f} deg vs 30 deg gives rel_error "
                f"{clump_err:.3%} (>20%) or lies outside 25-35 deg"
            )
        elif not shape_pass:
            fail_stage = "shape_effect"
            reasons.append("clump angle does not exceed the spherical baseline")
        else:
            fail_stage = "unknown"
            reasons.append("one or more predeclared checks failed")
        failure_reason = "; ".join(reasons)
        headline = f"FAIL {failure_reason}."
    return {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "case": CASE["code"],
        "headline": headline,
        "verdict": "PASS" if passed else "FAIL",
        "ref": {
            "repose_angle_clump": {
                "value": REF_CLUMP,
                "unit": "deg",
                "band_deg": list(CLUMP_BAND),
                "source": CASE["ref"][0]["source"],
                "verification_status": CASE["ref"][0]["verification_status"],
            },
            "repose_angle_sphere_baseline": {
                "value": REF_SPHERE,
                "unit": "deg",
                "source": CASE["ref"][1]["source"],
                "verification_status": CASE["ref"][1]["verification_status"],
            },
        },
        "got": {
            "repose_angle_clump": clump_got,
            "repose_angle_sphere_baseline": sphere_got,
            "clump_minus_sphere_deg": checks["shape_interlocking"]["clump_minus_sphere_deg"],
        },
        "rel_error": {
            "repose_angle_clump": clump_err,
            "repose_angle_sphere_baseline": sphere_err,
        },
        "tolerance": CASE["tolerance"],
        "checks": checks,
        "fail_stage": fail_stage,
        "failure_reason": failure_reason,
        "secondary_failure_modes": (
            [{
                "quantity": "repose_angle_sphere_baseline",
                "fail_stage": "quiescence_or_stability",
                "failure_reason": "sphere control did not provide a quiesced/stable baseline",
                "raw_angles_deg": [r["angle_profile_deg"] for r in sphere_rows],
                "quiesced": [r["quiesced"] for r in sphere_rows],
                "stable": [r["stable"] for r in sphere_rows],
            }]
            if sphere_rows and not sphere_valid else []
        ),
        "next_steps": [
            "Verify or replace the registered literature anchors with accessible primary sources.",
            "Implement or calibrate the requested Hertz-Mindlin normal branch for rigid clumps; do not interpret this linear-law run as Hertz-Mindlin validation.",
            "Diagnose the sphere-control energy gain/floor escape (timestep, contact damping, and containment) before using it as a shape-effect baseline.",
            "After the control is valid, test a thicker/lifted-box or rotating-drum protocol and a larger clump count to determine whether the 25-35 deg band is reachable without changing the reference.",
        ],
        "repro_cmd": CASE["repro_cmd"],
        "artifacts": [
            "benchmarks/DEM-CLUMP-REPOSE-BAND-V2/case.json",
            "benchmarks/DEM-CLUMP-REPOSE-BAND-V2/run.py",
            "benchmarks/DEM-CLUMP-REPOSE-BAND-V2/verdict.json",
            "artifacts/DEM-CLUMP-REPOSE-BAND-V2/results.json",
        ],
        "notes": (
            "Reference audit: both registered literature locators are unverified "
            "(WITHHELD); the 30 deg and 22 deg values were not changed. Implementation "
            "fidelity: the existing ClumpDEM granular engine exposes a linear "
            "spring-dashpot normal law, not the requested Hertz-Mindlin law; this "
            "run therefore validates the registered geometry/parameter benchmark on "
            "the available engine and records the contact-law mismatch as ecosystem "
            "friction. No solver defect was fixed in this mission."
        ),
    }


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        return None


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", choices=["clump", "sphere", "both"], default="both")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--all", action="store_true", help="run convergence, sensitivity, and baseline evidence")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", default="artifacts/DEM-CLUMP-REPOSE-BAND-V2")
    ap.add_argument("--quick", action="store_true", help="reduced smoke test; does not overwrite benchmark verdict")
    ap.add_argument("--no-positions", action="store_true")
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS)
    ap.add_argument("--pour-time", type=float, default=POUR_TIME)
    ap.add_argument("--dt", type=float, default=DT)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if args.all:
        cases = [
            ("clump", 1000, 0),
            ("clump", 2000, 0),
            ("clump", 2000, 1),
            ("sphere", 2000, 0),
        ]
    else:
        shapes = ["clump", "sphere"] if args.shape == "both" else [args.shape]
        cases = [(shape, args.n, seed) for shape in shapes for seed in seeds]

    save_positions = not args.no_positions
    if args.jobs > 1 and len(cases) > 1:
        with mp.Pool(processes=args.jobs) as pool:
            rows = pool.starmap(
                run_case,
                [(shape, n, seed, str(out_dir), args.quick, save_positions,
                  args.max_steps, args.pour_time, args.dt)
                 for shape, n, seed in cases],
            )
    else:
        rows = [
            run_case(shape, n, seed, str(out_dir), args.quick, save_positions,
                     args.max_steps, args.pour_time, args.dt)
            for shape, n, seed in cases
        ]

    verdict = build_verdict(rows)
    payload = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "case": CASE["code"],
        "protocol": CASE["implementation"]["protocol"],
        "params": {
            "member_radius_m": R,
            "density_kg_m3": RHO,
            "pour_height_m": H_POUR,
            "kn_N_per_m": KN,
            "mu": MU,
            "mu_roll": MU_ROLL,
            "dt_s": args.dt,
            "quiescence_mean_speed_m_s": Q_TOL,
            "max_steps": args.max_steps,
            "pour_time_s": args.pour_time,
            "floor_half_extent_m": FLOOR_HALF,
            "rolling_model": "coulomb",
            "rolling_lever": "com",
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "git_commit": git_commit(),
        },
        "rows": rows,
        "verdict": verdict,
        "wall_seconds": round(sum(float(r["wall_seconds"]) for r in rows), 3),
    }
    write_json(out_dir / "results.json", payload)
    write_json(out_dir / "verdict.json", verdict)
    if not args.quick:
        write_json(BENCH_DIR / "verdict.json", verdict)
    print(verdict["headline"])
    print(json.dumps(verdict, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
