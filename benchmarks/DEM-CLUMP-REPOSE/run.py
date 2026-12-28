#!/usr/bin/env python3
"""DEM-CLUMP-REPOSE (m35698, R1): clump particle repose angle vs spherical
baseline, quantifying the shape effect.

A *dumbbell* clump (two rigidly bonded spheres of radius ``particle_radius``,
touching members -> aspect ratio 2.0, matching the Ai et al. 2011 clump band)
is lattice-packed into a release box, dropped onto a frictional floor, and
allowed to quiesce; the natural pile's angle of repose is measured from the
upper envelope of the settled heap and cross-checked against the longest
slanted convex-hull edge.  A monodisperse *sphere* baseline of the same radius
is dropped identically so that the shape effect is isolated (all contact
parameters shared).

Protocol = block-drop (release-box collapse), the same engine-primitive
composition validated in CASE-DEM-CLUMP-REPOSE (m31746): lattice_packing +
ClumpDEM + measure_repose_angle.  It is fast enough for n=5000 (the
one-by-one rain-fall injection is O(n) steps per particle and infeasible at
this size in the pure-Python engine).

References (archived in-repo; original papers not directly accessible here):
* clump  -> 30.0 deg, centre of the 25-35 deg clump band
  (Ai, Zhao, Hoshino 2011, Granular Matter 13:529-542;
   docs/AUDIT_m15187_GAP-DEM-CLUMP.md).
* sphere -> 22.0 deg, glass-bead / spherical baseline ~20-22 deg
  (standard DEM literature, e.g. Luding 2008).

Decision rule (predeclared): PASS iff
    |repose_angle_clump - 30.0| / 30.0 <= 0.20
(the sphere baseline is reported for context, not gated).

One-command reproduction::

    python benchmarks/DEM-CLUMP-REPOSE/run.py --clump-type=dumbbell --mu=0.5 --n=5000

Every number in results.json / verdict.json is written by this script from the
live simulation (no hand-typed values).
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
    random_quaternions,
    single_sphere,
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
# Case spec (m35698 design)
# ---------------------------------------------------------------------------
R = 0.005            # m, member / sphere radius (spec particle_radius)
RHO = 2500.0         # kg/m3 (spec density)
G = 9.81             # m/s2 (spec gravity)
MU = 0.5             # sliding friction (spec friction_coeff)
MU_ROLL = 0.5        # rolling resistance (free parameter; chosen by probe)
KN = 150.0           # N/m, normal stiffness (quasi-static, stable)
DT = 5.0e-4          # s, ~0.027 * contact period at kn=150, R=0.005 (stable)
ZETA = 0.5           # normal damping ratio

# block-drop protocol
H_POUR = 0.10        # m, release height above the floor
FLOOR_HALF = 0.35    # m, floor half-extent (contains the spread pile)
SETTLE_CHUNK = 1000  # steps per quiescence probe
MIN_TAIL = 2000      # minimum settle steps before accepting quiescence
MAX_STEPS = 60000    # give-up cap (~30 s of simulation at dt=5e-4)
Q_TOL = 0.01         # m/s, quiescence gate (mean body speed)

REF = {
    "repose_angle_clump": 30.0,    # deg, Ai et al. 2011 (band 25-35)
    "repose_angle_sphere": 22.0,   # deg, glass-bead baseline
}
TOL = {"rel_tol": 0.2, "quantity": "repose_angle_clump"}


def make_dumbbell() -> ClumpParticle:
    """Dumbbell clump: two touching spheres of radius R (aspect ratio 2.0)."""
    return ClumpParticle(
        (SphereMember(np.array([-R, 0.0, 0.0]), R),
         SphereMember(np.array([+R, 0.0, 0.0]), R)),
        density=RHO, name="dumbbell",
    )


def make_sphere() -> ClumpParticle:
    """Spherical baseline: single sphere of radius R."""
    return single_sphere(R, density=RHO, name="sphere")


def iso_spacing(particle: ClumpParticle) -> float:
    """Isotropic lattice spacing safe for random orientations (no t=0 overlap)."""
    return 1.02 * 2.0 * particle.bounding_radius


def release_box_for(particle, n_target: int, *, lo=0.005, hi=0.30,
                    tol=0.05, iters=28, seed=0) -> dict:
    """Bisect the cubic release-box half-size to hit ``n_target`` particles."""
    rng = np.random.default_rng(seed)

    def count(s):
        pos, _ = lattice_packing(
            particle,
            (-s, -s, H_POUR - s), (s, s, H_POUR + s),
            spacing=(iso_spacing(particle),) * 3,
            jitter=2e-5, rng=rng,
        )
        return len(pos)

    n_lo, n_hi = count(lo), count(hi)
    if not (n_lo <= n_target <= n_hi):
        return {"box_half": None, "n_particles": 0, "rel_err": float("inf"),
                "out_of_range": True, "n_lo": n_lo, "n_hi": n_hi}
    for _ in range(int(iters)):
        s = 0.5 * (lo + hi)
        n = count(s)
        if abs(n - n_target) <= tol * n_target:
            break
        if n < n_target:
            lo = s
        else:
            hi = s
    s = 0.5 * (lo + hi)
    n = count(s)
    return {"box_half": float(s), "n_particles": int(n),
            "rel_err": float(abs(n - n_target) / n_target),
            "target": int(n_target), "out_of_range": False}


def run_drop(shape: str, n_target: int, seed: int, mu: float,
             mu_roll: float) -> dict:
    """Block-drop repose: pack a release box, drop it, settle, measure."""
    factory = make_dumbbell if shape == "dumbbell" else make_sphere
    p0 = factory()
    fill = release_box_for(p0, n_target, seed=seed)
    if fill["out_of_range"]:
        return {"shape": shape, "seed": seed, "n_particles": 0,
                "angle_profile_deg": None, "angle_hull_deg": None,
                "quiesced": False, "fail_stage": "release_out_of_range",
                "failure_reason": (f"n_target={n_target} outside achievable "
                                   f"[{fill['n_lo']}, {fill['n_hi']}]")}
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
        mu=mu, name="floor",
    )
    params = ContactParams(
        kn=KN, mu=mu, mu_roll=mu_roll, zeta=ZETA,
        rolling_model="coulomb", rolling_lever="com",
    )
    sim = ClumpDEM(particles, pos, quats, obstacles=[floor],
                   params=params, dt=DT)
    t0 = time.time()
    # ---- pour: let the block fall and collapse --------------------------- #
    pour_steps = int(0.20 / DT)
    sim.run(pour_steps)
    # ---- settle: quiescence-gated ---------------------------------------- #
    quiesced = False
    tail_steps = 0
    while sim.step_count < MAX_STEPS:
        sim.run(SETTLE_CHUNK)
        tail_steps += SETTLE_CHUNK
        vs = sim.velocity_spread()
        if tail_steps >= MIN_TAIL and vs["mean_speed"] < Q_TOL:
            quiesced = True
            break
    m = measure_repose_angle(sim.pos)
    wall_s = round(time.time() - t0, 1)

    def _f(key):
        v = m.get(key, float("nan"))
        return float(v) if np.isfinite(v) else None

    return {
        "shape": shape,
        "seed": seed,
        "n_particles": int(n),
        "n_members": int(sim.n_members),
        "angle_profile_deg": _f("angle_profile_deg"),
        "angle_hull_deg": _f("angle_hull_deg"),
        "hull_consistency_deg": _f("hull_consistency_deg"),
        "peak_height_m": _f("peak_height"),
        "max_radius_m": _f("max_radius"),
        "flank_points": int(m.get("flank_points", 0)),
        "quiesced": bool(quiesced),
        "tail_steps_used": int(tail_steps),
        "steps": int(sim.step_count),
        "time_s": float(sim.time),
        "wall_s": wall_s,
        "solid_volume_m3": float(sum(p.volume for p in sim.particles)),
        "mass_kg": float(sim.mass.sum()),
        "positions": sim.pos.copy(),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clump-type", default="dumbbell", choices=["dumbbell"])
    ap.add_argument("--mu", type=float, default=MU)
    ap.add_argument("--mu-roll", type=float, default=MU_ROLL)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"[run] clump={args.clump_type} mu={args.mu} mu_roll={args.mu_roll} "
          f"n={args.n} seed={args.seed} kn={KN} dt={DT}", flush=True)
    t_clump = run_drop("dumbbell", args.n, args.seed, args.mu, args.mu_roll)
    print(f"[run] clump done: n={t_clump['n_particles']} "
          f"angle_profile={t_clump['angle_profile_deg']} "
          f"quiesced={t_clump['quiesced']} wall={t_clump['wall_s']}s",
          flush=True)
    t_sphere = run_drop("sphere", args.n, args.seed, args.mu, args.mu_roll)
    print(f"[run] sphere done: n={t_sphere['n_particles']} "
          f"angle_profile={t_sphere['angle_profile_deg']} "
          f"quiesced={t_sphere['quiesced']} wall={t_sphere['wall_s']}s",
          flush=True)

    clump_pos = np.asarray(t_clump.pop("positions"), dtype=float)
    sphere_pos = np.asarray(t_sphere.pop("positions"), dtype=float)
    np.savez_compressed(out / "positions.npz",
                        clump=clump_pos, sphere=sphere_pos)

    clump_angle = t_clump["angle_profile_deg"]
    sphere_angle = t_sphere["angle_profile_deg"]

    def relerr(got, ref):
        if got is None:
            return None
        return abs(got - ref) / abs(ref)

    clump_err = relerr(clump_angle, REF["repose_angle_clump"])
    sphere_err = relerr(sphere_angle, REF["repose_angle_sphere"])
    clump_pass = (clump_err is not None and clump_err <= TOL["rel_tol"])
    verdict = "PASS" if clump_pass else "FAIL"

    results = {
        "case": "DEM-CLUMP-REPOSE",
        "mission_id": 35698,
        "round": 1,
        "protocol": "block-drop (release-box collapse)",
        "params": {
            "density": RHO, "gravity": G, "clump_type": args.clump_type,
            "num_particles": args.n, "friction_coeff": args.mu,
            "particle_radius": R, "mu_roll": args.mu_roll,
            "kn": KN, "dt": DT, "zeta": ZETA,
            "rolling_model": "coulomb", "rolling_lever": "com",
            "release_height_m": H_POUR, "floor_half_m": FLOOR_HALF,
            "quiescence_mean_speed": Q_TOL,
        },
        "clump": t_clump,
        "sphere": t_sphere,
        "ref": REF,
        "rel_error": {
            "repose_angle_clump": clump_err,
            "repose_angle_sphere": sphere_err,
        },
        "tolerance": TOL,
        "verdict": verdict,
    }
    (out / "results.json").write_text(json.dumps(results, indent=2))

    verdict_doc = {
        "mission_id": 35698,
        "round": 1,
        "verdict": verdict,
        "ref": {
            "repose_angle_clump_deg": REF["repose_angle_clump"],
            "repose_angle_sphere_deg": REF["repose_angle_sphere"],
        },
        "got": {
            "repose_angle_clump_deg": clump_angle,
            "repose_angle_sphere_deg": sphere_angle,
        },
        "rel_error": {
            "repose_angle_clump": clump_err,
            "repose_angle_sphere": sphere_err,
        },
        "tolerance": TOL,
        "repro_cmd": ("python benchmarks/DEM-CLUMP-REPOSE/run.py "
                      f"--clump-type={args.clump_type} --mu={args.mu} "
                      f"--mu-roll={args.mu_roll} --n={args.n} --seed={args.seed}"),
        "artifacts": ["case.json", "run.py", "results.json", "verdict.json"],
        "notes": (
            f"R1 (m35698): block-drop quasi-static deposition, kn={KN}, "
            f"dt={DT}, mu={args.mu}, mu_roll={args.mu_roll}, coulomb/com "
            f"rolling, n={args.n}. clump angle {clump_angle} deg vs ref "
            f"{REF['repose_angle_clump']} deg (rel err "
            f"{None if clump_err is None else round(100*clump_err,1)}%); "
            f"sphere baseline {sphere_angle} deg vs ref "
            f"{REF['repose_angle_sphere']} deg. Refs verified against in-repo "
            f"knowledge base (Ai et al. 2011 clump band 25-35 deg; glass-bead "
            f"sphere ~20-22 deg); original papers not directly accessible."
        ),
    }
    (out / "verdict.json").write_text(json.dumps(verdict_doc, indent=2))

    print(f"[verdict] {verdict}: clump={clump_angle} deg "
          f"(ref {REF['repose_angle_clump']}, err "
          f"{None if clump_err is None else round(100*clump_err,1)}%), "
          f"sphere={sphere_angle} deg (ref {REF['repose_angle_sphere']})",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
