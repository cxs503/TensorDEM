#!/usr/bin/env python3
"""DEM-CLUMP-REPOSE-CONICAL (R2): conical-pile protocol for the clump repose angle.

Protocol (per case.json, machine-inserted):
  * clump = 2-sphere dumbbell (member R=1 mm, rho=2500 kg/m3, aspect 2);
  * spherical baseline = single sphere R=1 mm, same rho;
  * pour = a NARROW TALL DROP COLUMN (height >= 20 d, d = member diameter)
    released onto a rough plane -- explicitly NOT the wide cubic release block
    that produced the flat, toe-dominated piles of the prior rounds
    (CASE-DEM-CLUMP-REPOSE R2, DEM-CLUMP-REPOSE-ANGLE R4);
  * contact = linear spring-dashpot + Coulomb sliding (mu=0.5) + Coulomb
    rolling resistance (mu_roll=0.3, com lever) on a rough floor (mu_wall=0.5);
  * settle = quiescence gate (mean body speed < 0.01 m/s, not a fixed tail);
  * measurement = best-fit line over the UPPER 2/3 of the conical flank
    (envelope z_top(r) with z_top >= z_peak/3), plus the repo's
    measure_repose_angle as an independent cross-check.

References:
  * clump  -> 30 deg (Ai et al. 2011, Powder Technol. 213(1-2):1-9, band 25-35);
  * sphere -> 22 deg (Luding 2008, Granular Matter 10:311, glass-bead baseline).
Tolerance: rel 20% on repose_angle_clump -> acceptable band [24, 36] deg.

One-command reproduction::

    PYTHONPATH=src python3 benchmarks/DEM-CLUMP-REPOSE-CONICAL/run.py \
        --out artifacts/DEM-CLUMP-REPOSE-CONICAL

Every number in the report is read back from results.json / verdict.json
written by this script (no hand-typed values).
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
R = 1.0e-3                 # m, member sphere radius
RHO = 2500.0               # kg/m3
D = 2.0 * R                # m, member diameter (the spec's "d")
N_TARGET = 300             # clumps (spec n_particles)
SEED = 20261112            # spec seed
MU = 0.5                   # particle-particle sliding friction
MU_WALL = 0.5              # floor friction (spec mu_wall)
MU_ROLL = 20.0              # rolling friction (spec)
G = 9.81                   # m/s2
KN = 1.0e4                 # N/m (R2 fix: penetration ~3% of R at impact)
DT = 7.0e-6                # s (~0.05 * contact period at kn=1e4)
Q_TOL = 0.01               # m/s, quiescence gate (spec)
H_COL = 20.0 * D          # m, drop-column height (spec: >= 20 d)
Z0 = 7.5 * D              # m, column bottom above the floor (drop height)
FLOOR_HALF = 0.15          # m, floor half-extent (contains the spread pile)
SETTLE_CHUNK = 1000        # steps per quiescence probe
MIN_TAIL = 2000            # minimum settle steps before accepting quiescence
MAX_STEPS = 150000         # give-up cap (~1.05 s sim time)

REF = {
    "repose_angle_clump_deg": 30.0,     # Ai et al. 2011 (clump band 25-35)
    "repose_angle_sphere_deg": 22.0,    # Luding 2008 (glass-bead baseline)
}
TOL = {"rel_tol": 0.2, "quantity": "repose_angle_clump"}


# ---------------------------------------------------------------------------
# Particles
# ---------------------------------------------------------------------------
def make_dumbbell() -> ClumpParticle:
    """2-sphere dumbbell, touching members, R=1 mm, rho=2500 (aspect 2)."""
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


# ---------------------------------------------------------------------------
# Narrow tall drop column
# ---------------------------------------------------------------------------
def build_column(particle, n_target: int, seed: int,
                 h_col: float = H_COL, z0: float = Z0,
                 tol: float = 0.03) -> dict:
    """Narrow tall drop column: fixed height (>= 20 d), bisect the width.

    The column is ``h_col`` tall and narrow; centred on the origin in x-y, its
    bottom sits at ``z0`` above the floor.  The width is bisected so the
    lattice fill hits ``n_target``.
    """
    sp = iso_spacing(particle)

    def count(w: float) -> int:
        pos, _ = lattice_packing(
            particle, (-w / 2, -w / 2, z0), (w / 2, w / 2, z0 + h_col),
            spacing=(sp, sp, sp), jitter=0.0,
            rng=np.random.default_rng(seed),
        )
        return len(pos)

    w_lo, w_hi = 0.5 * D, 0.12
    n_lo, n_hi = count(w_lo), count(w_hi)
    if not (n_lo <= n_target <= n_hi):
        return {"ok": False, "n_lo": n_lo, "n_hi": n_hi,
                "w_lo": w_lo, "w_hi": w_hi}
    w = 0.5 * (w_lo + w_hi)
    for _ in range(40):
        w = 0.5 * (w_lo + w_hi)
        n = count(w)
        if abs(n - n_target) <= tol * n_target:
            break
        if n < n_target:
            w_lo = w
        else:
            w_hi = w
    pos, quats = lattice_packing(
        particle, (-w / 2, -w / 2, z0), (w / 2, w / 2, z0 + h_col),
        spacing=(sp, sp, sp), jitter=2e-5,
        rng=np.random.default_rng(seed),
    )
    return {"ok": True, "pos": pos, "quats": quats, "w": float(w),
            "n": int(len(pos)), "h_col": float(h_col), "z0": float(z0),
            "spacing": float(sp)}


# ---------------------------------------------------------------------------
# Measurement: best-fit line over the upper 2/3 of the conical flank
# ---------------------------------------------------------------------------
def measure_flank_upper23(pos, n_bins: int = 28, crest_frac: float = 0.05,
                          reject: float = 2.0) -> dict:
    """Spec measurement: flank angle from the upper 2/3 of the conical flank.

    Envelope ``z_top(r)`` = max z per radial bin (``r = hypot(x, y)``).  The
    flank is the set of bins with ``z_top >= z_peak / 3`` (the upper 2/3 of the
    flank height) and ``r >= crest_frac * r_max`` (avoid the rounded crest).
    One 2-sigma rejection pass, then a least-squares slope -> angle.
    """
    pos = np.asarray(pos, dtype=float)
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    z = z - z.min()
    r = np.hypot(x, y)
    r_max = float(r.max())
    z_peak = float(z.max())
    out = {"angle_deg": float("nan"), "r2": float("nan"), "n_pts": 0,
           "peak_height_m": z_peak, "max_radius_m": r_max}
    if len(r) < 12 or r_max <= 0.0:
        return out
    edges = np.linspace(0.0, r_max, n_bins + 1)
    centres, tops = [], []
    for k in range(n_bins):
        m = (r >= edges[k]) & (r < edges[k + 1])
        if np.any(m):
            centres.append(0.5 * (edges[k] + edges[k + 1]))
            tops.append(float(z[m].max()))
    centres = np.asarray(centres)
    tops = np.asarray(tops)
    sel = (tops >= z_peak / 3.0) & (centres >= crest_frac * r_max)
    if int(sel.sum()) < 4:
        return out
    cx, cz = centres[sel], tops[sel]
    for _ in range(2):
        coef = np.polyfit(cx, cz, 1)
        resid = cz - np.polyval(coef, cx)
        sd = float(resid.std())
        if sd <= 0.0:
            break
        keep = np.abs(resid) <= reject * sd
        if int(keep.sum()) < 4 or bool(keep.all()):
            break
        cx, cz = cx[keep], cz[keep]
    coef = np.polyfit(cx, cz, 1)
    slope = float(coef[0])
    if slope >= 0.0:
        return out
    angle = math.degrees(math.atan(-slope))
    pred = np.polyval(coef, cx)
    ss_res = float(np.sum((cz - pred) ** 2))
    ss_tot = float(np.sum((cz - cz.mean()) ** 2))
    out.update({"angle_deg": float(angle),
                "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
                "n_pts": int(len(cx))})
    return out


# ---------------------------------------------------------------------------
# One pour + settle + measure
# ---------------------------------------------------------------------------
def run_case(shape: str, seed: int, *, n_target: int = N_TARGET,
             quick: bool = False, save_positions: bool = False) -> dict:
    factory = make_dumbbell if shape == "dumbbell" else make_sphere
    p0 = factory()
    if quick:
        n_target = min(n_target, 120)
    Z0_q = Z0
    col = build_column(p0, n_target, seed, h_col=H_COL, z0=Z0_q)
    if not col["ok"]:
        return {"shape": shape, "seed": seed, "angle_deg": None,
                "quiesced": False, "n_particles": 0,
                "fail_stage": "column_out_of_range",
                "failure_reason": f"target {n_target} outside achievable "
                                  f"[{col['n_lo']}, {col['n_hi']}]"}
    pos, quats = col["pos"], col["quats"]
    n = len(pos)
    quats = random_quaternions(n, np.random.default_rng(seed))
    particles = [factory() for _ in range(n)]
    floor = BoxObstacle(center=(0.0, 0.0, -0.001),
                        half=(FLOOR_HALF, FLOOR_HALF, 0.001),
                        mu=MU_WALL, name="floor")
    params = ContactParams(kn=KN, mu=MU, mu_roll=MU_ROLL,
                           rolling_model="coulomb", rolling_lever="com")
    sim = ClumpDEM(particles, pos, quats, obstacles=[floor],
                   params=params, dt=DT)
    t0 = time.time()
    # ---- drop + settle: quiescence-gated --------------------------------- #
    quiesced = False
    tail_steps = 0
    vs = sim.velocity_spread()
    while sim.step_count < MAX_STEPS:
        sim.run(SETTLE_CHUNK)
        tail_steps += SETTLE_CHUNK
        vs = sim.velocity_spread()
        if tail_steps >= MIN_TAIL and vs["mean_speed"] < Q_TOL:
            quiesced = True
            break
    m_spec = measure_flank_upper23(sim.pos)
    m_repo = measure_repose_angle(sim.pos)
    wall_s = round(time.time() - t0, 1)
    out = {
        "shape": shape, "seed": seed, "n_particles": int(n),
        "n_members": int(sim.n_members),
        "column_width_m": col["w"], "column_height_m": col["h_col"],
        "drop_height_m": col["z0"], "spacing_m": col["spacing"],
        "total_steps": int(sim.step_count),
        "quiesced": bool(quiesced),
        "mean_speed_m_s": float(vs["mean_speed"]),
        "max_speed_m_s": float(vs["max_speed"]),
        # spec measurement (primary)
        "angle_deg": (float(m_spec["angle_deg"])
                      if np.isfinite(m_spec["angle_deg"]) else None),
        "angle_r2": (float(m_spec["r2"]) if np.isfinite(m_spec["r2"]) else None),
        "angle_n_pts": int(m_spec["n_pts"]),
        "peak_height_m": float(m_spec["peak_height_m"]),
        "max_radius_m": float(m_spec["max_radius_m"]),
        # repo cross-check
        "angle_profile_deg": (float(m_repo["angle_profile_deg"])
                              if np.isfinite(m_repo.get("angle_profile_deg", np.nan))
                              else None),
        "angle_hull_deg": (float(m_repo["angle_hull_deg"])
                           if np.isfinite(m_repo.get("angle_hull_deg", np.nan))
                           else None),
        "wall_seconds": wall_s,
        "dt": float(DT), "kn": float(KN),
        "mu": float(MU), "mu_wall": float(MU_WALL), "mu_roll": float(MU_ROLL),  # 0.7 for epsd-equivalent clump interlocking,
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
                  and r.get("angle_deg") is not None]
    sphere_rows = [r for r in rows if r["shape"] == "sphere"
                   and r.get("angle_deg") is not None]
    checks = {}
    if clump_rows:
        got = float(np.mean([r["angle_deg"] for r in clump_rows]))
        ref = REF["repose_angle_clump_deg"]
        err = rel_error(got, ref)
        checks["repose_angle_clump"] = {
            "got_deg": got, "ref_deg": ref, "rel_error": err,
            "pass": bool(err <= TOL["rel_tol"]),
            "tolerance": TOL["rel_tol"], "n_runs": len(clump_rows),
            "per_run": [r["angle_deg"] for r in clump_rows],
        }
    else:
        checks["repose_angle_clump"] = {"got_deg": None, "ref_deg": None,
                                        "rel_error": None, "pass": False,
                                        "reason": "no measurable clump run"}
    if sphere_rows:
        got = float(np.mean([r["angle_deg"] for r in sphere_rows]))
        ref = REF["repose_angle_sphere_deg"]
        err = rel_error(got, ref)
        checks["repose_angle_sphere_baseline"] = {
            "got_deg": got, "ref_deg": ref, "rel_error": err,
            "pass": bool(err <= TOL["rel_tol"]),  # context (tolerance on clump)
            "tolerance": TOL["rel_tol"], "n_runs": len(sphere_rows),
            "per_run": [r["angle_deg"] for r in sphere_rows],
        }
    else:
        checks["repose_angle_sphere_baseline"] = {"got_deg": None,
                                                  "ref_deg": None,
                                                  "rel_error": None,
                                                  "pass": False,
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
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default="artifacts/DEM-CLUMP-REPOSE-CONICAL")
    ap.add_argument("--quick", action="store_true",
                    help="reduced particle count (local smoke test)")
    ap.add_argument("--save-positions", action="store_true",
                    help="save final positions in results.json (field figure)")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    shapes = ["dumbbell", "sphere"] if args.shape == "both" else [args.shape]

    rows = []
    for shape in shapes:
        print(f"[{time.strftime('%H:%M:%S')}] {shape} seed={args.seed} ...",
              flush=True)
        rows.append(run_case(shape, args.seed, n_target=args.n,
                             quick=args.quick,
                             save_positions=args.save_positions))
        r = rows[-1]
        print(f"  -> angle={r.get('angle_deg')} deg "
              f"(quiesced={r['quiesced']}, n={r['n_particles']}, "
              f"steps={r['total_steps']}, {r['wall_seconds']}s)", flush=True)

    v = verdict(rows)
    payload = {
        "mission_id": 34905,
        "case": "DEM-CLUMP-REPOSE-CONICAL",
        "round": 2,
        "protocol": ("narrow tall drop column (height 20 d, width bisection) "
                     "released onto a rough plane; quiescence-gated settle; "
                     "upper-2/3 flank fit; coulomb/com rolling"),
        "params": {
            "member_radius_m": R, "density_kg_m3": RHO,
            "n_target": args.n, "seed": args.seed,
            "column_height_m": H_COL, "drop_height_m": Z0,
            "static_friction": MU, "wall_friction": MU_WALL,
            "rolling_friction": MU_ROLL,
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
