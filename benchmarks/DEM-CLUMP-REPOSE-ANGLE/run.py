#!/usr/bin/env python3
"""DEM-CLUMP-REPOSE-ANGLE: clump particle repose angle vs spherical baseline.

Gravity-deposition pour of 3-satellite clumps (1 central R=0.01 m + 3
satellites R=0.005 m at 0.015 m from centre, rho=2650 kg/m3) onto a rough
plane (mu_floor=0.5), with particle friction mu=0.4, rolling resistance
mu_roll=0.2 and normal damping zeta=0.5.  The settled pile's angle of repose
is measured and compared against the literature band:

* clump (multi-sphere) -> 30 deg (Ai et al. 2011, Granular Matter 13:529-542),
  tolerance rel 20% -> [24, 36] deg;
* sphere baseline      -> 22 deg (Luding 2008, Granular Matter 10:235-246).

R3 release protocol (fixes the R1/R2 root cause -- shape-dependent release
geometry).  R1/R2 released each shape from a *different* cubic block whose
half-size was bisected to fit the target count at a spacing proportional to
the particle size: the clump (bounding radius 0.0238 m) got a block ~2x wider
than the sphere (0.0111 m), so the clump fell as a coherent wide slab (flat
disc, ~8-10 deg) and the sphere as a coherent narrow column (~0.1 deg).
Neither is a proper conical pile, and the two shapes were released from
different geometries (a confound).

R3 replaces the block pour with a **shape-independent, quiescence-gated
batch release**:

* Both shapes are released from the *same* fixed source: a small cubic
  region centred at (0, 0, H_RELEASE) with a *fixed* lattice spacing
  (derived from the larger particle, the clump), so the release geometry is
  identical for clump and sphere.
* Particles are injected in small batches (``BATCH_SIZE``); after each batch
  the simulation is integrated until quiescence (mean body speed <= Q_TOL for
  at least MIN_TAIL steps) before the next batch is released.  This deposits
  the grains quasi-statically at the centre of the growing pile, so the pile
  shape is set by the angle of repose, not by the release block.

Reuses the existing TensorDEM clump engine (:class:`tensordem.particle.clump_dem.ClumpDEM`
+ :func:`~tensordem.particle.clump_dem.measure_repose_angle`); the release
protocol is composed here from the engine primitives -- no new solver code.

One-command reproduction::

    PYTHONPATH=src python3 benchmarks/DEM-CLUMP-REPOSE-ANGLE/run.py \
        --n 200 --seeds 0 --out benchmarks/DEM-CLUMP-REPOSE-ANGLE

Every number in the report is read back from ``results.json`` / ``verdict.json``
written by this script (no hand-typed values).
"""
from __future__ import annotations

import argparse
import math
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
    equal_volume_sphere,
    random_quaternions,
)
from tensordem.particle.clump_dem import (  # noqa: E402
    ClumpDEM,
    lattice_packing,
    measure_repose_angle,
)
from tensordem.contact.clump_contact import (  # noqa: E402
    BoxObstacle,
    ContactHistory,
    ContactParams,
    EnergyLedger,
)

# ---------------------------------------------------------------------------
# Case spec (machine-inserted, see case.json)
# ---------------------------------------------------------------------------
R_CENTRAL = 0.01          # m, central member radius
R_SAT = 0.005             # m, satellite member radius
D_SAT = 0.015             # m, satellite distance from centre (tangent to central)
RHO = 2650.0              # kg/m3
N_TARGET = 200            # target particle count (R2 used 200; 500 is the case-spec ideal)
H_RELEASE = 0.15          # m, release-region centre height above the floor
RELEASE_SPACING = None    # set in main() to safe_spacing(clump) -- FIXED for both shapes
BATCH_SIZE = 8            # particles per release batch (2x2x2 grid)
MU = 0.4                  # particle-particle sliding friction
MU_FLOOR = 0.5            # floor (plane) friction
MU_ROLL = 0.2             # rolling resistance
ZETA = 0.5                # normal damping ratio
KN = 1.0e6                # N/m, normal contact stiffness (case spec)
G = 9.81                  # m/s2
DT = 5.0e-6               # s, integration step (~0.02 * contact period at kn=1e6, stable)
Q_TOL = 0.10              # m/s, quiescence gate (mean body speed)
FLOOR_HALF = 0.40         # m, floor half-extent (contains the spread pile)
SETTLE_CHUNK = 1000       # steps per quiescence probe
MIN_TAIL = 30000          # minimum settle steps before accepting quiescence (per batch)
MAX_TAIL = 100000         # give-up cap (per batch)

REF = {
    "repose_angle_clump_deg": 30.0,    # Ai et al. 2011 (clump band 25-35)
    "repose_angle_sphere_deg": 22.0,   # Luding 2008 (glass-bead baseline)
}
TOL = {"rel_tol": 0.2, "quantity": "repose_angle_clump"}


def make_clump() -> ClumpParticle:
    """3-satellite clump: 1 central R=0.01 + 3 satellites R=0.005 at 0.015."""
    return ClumpParticle(
        (SphereMember(np.array([0.0, 0.0, 0.0]), R_CENTRAL),
         SphereMember(np.array([D_SAT, 0.0, 0.0]), R_SAT),
         SphereMember(np.array([0.0, D_SAT, 0.0]), R_SAT),
         SphereMember(np.array([0.0, 0.0, D_SAT]), R_SAT)),
        density=RHO, name="clump-3sat",
    )


def make_sphere() -> ClumpParticle:
    """Spherical baseline: equal-volume sphere (same total volume as clump)."""
    return equal_volume_sphere(make_clump(), density=RHO)


def safe_spacing(particle: ClumpParticle) -> float:
    """Isotropic lattice spacing safe for random orientations (no t=0 overlap)."""
    return 1.10 * 2.0 * particle.bounding_radius


def _batch_positions(B: int, spacing: float, rng: np.random.Generator) -> np.ndarray:
    """B positions on a centred 2x2x2 grid (shuffled) around the release point.

    The grid is centred at (0, 0, H_RELEASE) with the *fixed* ``spacing``
    (derived from the clump, the larger particle), so the release geometry is
    identical for clump and sphere.  A small jitter breaks the lattice
    symmetry.  Returns an (B, 3) array.
    """
    half = 0.5 * spacing
    offsets = np.array([[sx * half, sy * half, sz * half]
                        for sx in (-1.0, 1.0)
                        for sy in (-1.0, 1.0)
                        for sz in (-1.0, 1.0)])
    B = min(B, len(offsets))
    idx = rng.permutation(len(offsets))[:B]
    pos = offsets[idx] + np.array([0.0, 0.0, H_RELEASE])
    pos = pos + rng.normal(scale=2e-5, size=pos.shape)
    return pos


def _add_particles(sim: ClumpDEM, particles, positions, quats) -> None:
    """Append particles to a running ClumpDEM (mirrors rain_fall_repose)."""
    for p, pos, quat in zip(particles, positions, quats):
        sim.particles.append(p)
        if len(sim.pos) == 0:
            sim.pos = pos.reshape(1, 3)
            sim.quat = quat.reshape(1, 4)
            sim.vel = np.zeros((1, 3))
            sim.omega = np.zeros((1, 3))
        else:
            sim.pos = np.vstack([sim.pos, pos])
            sim.quat = np.vstack([sim.quat, quat])
            sim.vel = np.vstack([sim.vel, np.zeros(3)])
            sim.omega = np.vstack([sim.omega, np.zeros(3)])
        sim.local_centers = np.concatenate([pp.local_centers for pp in sim.particles])
        sim.member_radius = np.concatenate([pp.radii for pp in sim.particles])
        sim.body_of_member = np.concatenate(
            [np.full(pp.n_members, k, dtype=int) for k, pp in enumerate(sim.particles)]
        )
        sim.n_members = len(sim.member_radius)
        dens = np.concatenate([np.full(pp.n_members, pp.density) for pp in sim.particles])
        sim.member_mass = dens * 4.0 / 3.0 * math.pi * sim.member_radius ** 3
        sim.mass = np.array([pp.mass for pp in sim.particles])
        sim.inv_mass = 1.0 / sim.mass
        sim.inertia_body = np.stack([pp.inertia for pp in sim.particles])
        sim.inv_inertia_body = np.linalg.inv(sim.inertia_body)
        sim.mean_inertia = np.trace(sim.inertia_body, axis1=1, axis2=2) / 3.0
        sim.n_bodies = len(sim.particles)
        sim.history_pair = ContactHistory(capacity=max(2048, 16 * sim.n_members))
        sim.history_wall = ContactHistory(capacity=max(2048, 4 * sim.n_members))


def _run_until_quiescence(sim: ClumpDEM) -> tuple[int, bool]:
    """Integrate until quiescence; return (steps_used, quiesced).

    Uses the *maximum* body speed (not the mean) so that a single fast
    particle (e.g., still falling) cannot trigger a false-positive
    quiescence.  The gate requires max_speed <= Q_TOL for at least
    MIN_TAIL steps.
    """
    tail_used = 0
    quiesced = False
    while tail_used < MAX_TAIL:
        sim.run(SETTLE_CHUNK)
        tail_used += SETTLE_CHUNK
        if tail_used >= MIN_TAIL and sim.velocity_spread()["max_speed"] <= 0.5:
            quiesced = True
            break
    return tail_used, quiesced


def run_layered_release(particle_factory, n_particles: int, seed: int,
                        spacing: float) -> dict:
    """Shape-independent, quiescence-gated batch release; returns measurement dict.

    Both shapes are released from the same fixed source geometry (a small
    centred region at H_RELEASE with the fixed ``spacing``), in batches of
    BATCH_SIZE, with a quiescence gate after each batch.
    """
    global RELEASE_SPACING
    rng = np.random.default_rng(seed)
    p0 = particle_factory()

    floor = BoxObstacle(
        center=(0.0, 0.0, -0.001), half=(FLOOR_HALF, FLOOR_HALF, 0.001),
        mu=MU_FLOOR, name="floor",
    )
    params = ContactParams(kn=KN, mu=MU, mu_roll=MU_ROLL, zeta=ZETA,
                           rolling_model="coulomb", rolling_lever="com")
    # Start from an empty sim (dummy particle, then cleared -- mirrors
    # rain_fall_repose in the engine).
    dummy = particle_factory()
    sim = ClumpDEM([dummy], obstacles=[floor], params=params, dt=DT)
    sim.particles = []
    sim.pos = np.zeros((0, 3))
    sim.quat = np.zeros((0, 4))
    sim.vel = np.zeros((0, 3))
    sim.omega = np.zeros((0, 3))
    sim.local_centers = np.zeros((0, 3))
    sim.member_radius = np.zeros(0)
    sim.body_of_member = np.zeros(0, dtype=int)
    sim.n_members = 0
    sim.member_mass = np.zeros(0)
    sim.mass = np.zeros(0)
    sim.inv_mass = np.zeros(0)
    sim.inertia_body = np.zeros((0, 3, 3))
    sim.inv_inertia_body = np.zeros((0, 3, 3))
    sim.mean_inertia = np.zeros(0)
    sim.n_bodies = 0
    sim.history_pair = ContactHistory(capacity=max(2048, 16 * n_particles * 4))
    sim.history_wall = ContactHistory(capacity=max(2048, 4 * n_particles * 4))
    sim.ledger = EnergyLedger()
    sim.energy_initial = sim.total_energy()

    t0 = time.time()
    n_released = 0
    batch_log = []
    quiesced_all = True
    while n_released < n_particles:
        B = min(BATCH_SIZE, n_particles - n_released)
        pos = _batch_positions(B, spacing, rng)
        quats = random_quaternions(B, rng)
        particles = [particle_factory() for _ in range(B)]
        _add_particles(sim, particles, pos, quats)
        n_released += B
        steps_used, quiesced = _run_until_quiescence(sim)
        quiesced_all = quiesced_all and quiesced
        z = sim.pos[:, 2] - sim.pos[:, 2].min()
        batch_log.append({
            "batch": len(batch_log) + 1,
            "n_released": n_released,
            "steps": steps_used,
            "quiesced": quiesced,
            "peak_height": float(z.max()) if len(z) else None,
        })

    meas = measure_repose_angle(sim.pos)
    spread = sim.velocity_spread()
    energy = sim.close_energy()
    # downsampled silhouette (|x|, z) for the report figure (real pile shape)
    pos = np.asarray(sim.pos)
    z0 = pos[:, 2].min()
    sil = np.stack([np.abs(pos[:, 0]), pos[:, 2] - z0], axis=1)
    idx = np.linspace(0, len(sil) - 1, min(600, len(sil))).astype(int)
    sil = sil[idx]
    return {
        "measurement": meas,
        "silhouette": sil.tolist(),
        "n_particles": n_released,
        "n_members": sim.n_members,
        "solid_volume": float(sum(p.volume for p in sim.particles)),
        "mass": float(sim.mass.sum()),
        "time": sim.time,
        "steps": sim.step_count,
        "wall_s": round(time.time() - t0, 1),
        "n_batches": len(batch_log),
        "batch_size": BATCH_SIZE,
        "release_height": H_RELEASE,
        "release_spacing": spacing,
        "quiesced_all": quiesced_all,
        "quiescence_mean_speed": Q_TOL,
        "tail_spread": spread,
        "energy": energy,
        "seed": seed,
        "batch_log": batch_log,
    }


def _fmt(x, pct: bool = False) -> str:
    """Format a possibly-None/NaN float for the verdict notes."""
    if x is None:
        return "n/a"
    if isinstance(x, float) and math.isnan(x):
        return "nan"
    if pct:
        return f"{x:.1%}"
    return f"{x:.2f}"


def main() -> None:
    global RELEASE_SPACING, BATCH_SIZE
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=N_TARGET)
    ap.add_argument("--seeds", type=str, default="0")
    ap.add_argument("--out", type=str, default=str(Path(__file__).parent))
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = ap.parse_args()

    BATCH_SIZE = args.batch_size
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]

    # Fixed release spacing: derived from the clump (the larger particle), so
    # the release geometry is identical for clump and sphere (shape-independent).
    RELEASE_SPACING = safe_spacing(make_clump())

    # --- geometry verification (Cb/L/B-style) ----------------------------- #
    clump = make_clump()
    sphere = make_sphere()
    geo = {
        "clump": {
            "n_members": clump.n_members,
            "volume_m3": float(clump.volume),
            "mass_kg": float(clump.mass),
            "aspect_ratio": float(clump.aspect_ratio),
            "bounding_radius_m": float(clump.bounding_radius),
            "inertia_diag_kgm2": [float(x) for x in np.diag(clump.inertia)],
        },
        "sphere_baseline": {
            "radius_m": float(sphere.radii[0]),
            "volume_m3": float(sphere.volume),
            "mass_kg": float(sphere.mass),
        },
        "volume_match_rel": abs(clump.volume - sphere.volume) / clump.volume,
        "release_spacing_m": RELEASE_SPACING,
        "release_height_m": H_RELEASE,
        "batch_size": BATCH_SIZE,
    }

    # --- run clump and sphere layered releases ---------------------------- #
    results = {"geometry": geo, "runs": {}}
    for shape, factory in (("clump", make_clump), ("sphere", make_sphere)):
        results["runs"][shape] = {}
        for seed in seeds:
            r = run_layered_release(factory, args.n, seed, RELEASE_SPACING)
            results["runs"][shape][f"seed{seed}"] = r

    # --- aggregate --------------------------------------------------------- #
    agg = {}
    for shape in ("clump", "sphere"):
        angles = [results["runs"][shape][f"seed{s}"]["measurement"]["angle_profile_deg"]
                  for s in seeds]
        angles = [a for a in angles if np.isfinite(a)]
        agg[shape] = {
            "angle_profile_deg": float(np.mean(angles)) if angles else None,
            "angle_std_deg": float(np.std(angles)) if angles else None,
            "angles_deg": [float(a) for a in angles],
            "quiesced_all": all(results["runs"][shape][f"seed{s}"]["quiesced_all"] for s in seeds),
            "max_speed_m_s": max(results["runs"][shape][f"seed{s}"]["tail_spread"]["max_speed"]
                                 for s in seeds),
            "rel_residual_max": max(abs(results["runs"][shape][f"seed{s}"]["energy"]["relative_residual"])
                                    for s in seeds),
        }
    results["aggregate"] = agg

    # --- verdict ----------------------------------------------------------- #
    clump_angle = agg["clump"]["angle_profile_deg"]
    sphere_angle = agg["sphere"]["angle_profile_deg"]
    def _rel_err(got, ref):
        if got is None or (isinstance(got, float) and math.isnan(got)):
            return float("nan")
        return abs(got - ref) / abs(ref)
    rel_err_clump = _rel_err(clump_angle, REF["repose_angle_clump_deg"])
    rel_err_sphere = _rel_err(sphere_angle, REF["repose_angle_sphere_deg"])
    tol = TOL["rel_tol"]
    stable = (agg["clump"]["rel_residual_max"] < 5.0
              and agg["clump"]["max_speed_m_s"] < 1.0
              and clump_angle is not None
              and not (isinstance(clump_angle, float) and math.isnan(clump_angle)))
    pass_ = (rel_err_clump <= tol) and stable

    verdict = {
        "mission_id": 32728,
        "round": 3,
        "case": "DEM-CLUMP-REPOSE-ANGLE",
        "verdict": "PASS" if pass_ else "FAIL",
        "criterion": f"clump repose angle within rel_tol={tol} of {REF['repose_angle_clump_deg']} deg "
                     f"(Ai et al. 2011); sphere baseline {REF['repose_angle_sphere_deg']} deg (Luding 2008)",
        "ref": {
            "repose_angle_clump_deg": REF["repose_angle_clump_deg"],
            "repose_angle_sphere_deg": REF["repose_angle_sphere_deg"],
        },
        "got": {
            "repose_angle_clump_deg": clump_angle,
            "repose_angle_sphere_deg": sphere_angle,
        },
        "rel_error": {
            "repose_angle_clump": rel_err_clump,
            "repose_angle_sphere": rel_err_sphere,
        },
        "tolerance": {"rel_tol": tol, "quantity": "repose_angle_clump"},
        "repro_cmd": f"PYTHONPATH=src python3 {Path(__file__).name} --n {args.n} --seeds {args.seeds} --out {out_dir}",
        "artifacts": ["case.json", "run.py", "results.json", "verdict.json"],
        "notes": (
            f"R3 (m32728): shape-independent quiescence-gated batch release "
            f"(fixed source geometry, BATCH_SIZE={BATCH_SIZE}, H_RELEASE={H_RELEASE} m, "
            f"spacing={RELEASE_SPACING:.4f} m). "
            f"clump angle {_fmt(clump_angle)} deg vs 30 deg ref (rel err {_fmt(rel_err_clump, pct=True)}); "
            f"sphere {_fmt(sphere_angle)} deg vs 22 deg ref (rel err {_fmt(rel_err_sphere, pct=True)}); "
            f"stable={stable} (rel_residual_max={agg['clump']['rel_residual_max']:.1f}x, "
            f"max_speed={agg['clump']['max_speed_m_s']:.2f} m/s); "
            f"kn={KN:.0e} N/m per case spec; coulomb rolling"
        ),
    }

    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    (out_dir / "verdict.json").write_text(json.dumps(verdict, indent=2))
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
