#!/usr/bin/env python3
"""DEM-CLUMP-REPOSE-CALIB-BAND (R1): rolling-resistance reachability vs Ai et al. 2011 band.

Protocol (per case.json, machine-inserted):
  * clump = 2-sphere dumbbell (member R=1 mm, rho=2500 kg/m3, aspect 2);
  * pour = a NARROW TALL DROP COLUMN (height >= 20 d, d = member diameter)
    released onto a rough plane -- explicitly NOT the wide cubic release block
    that produced the flat, toe-dominated piles of the earlier rounds;
  * contact = linear spring-dashpot + Coulomb sliding (mu=0.5) + Coulomb
    rolling resistance (mu_roll swept 0.0..1.0, com lever) on a rough floor
    (mu_wall=0.5);
  * settle = quiescence gate (mean body speed < 0.01 m/s, not a fixed tail);
  * measurement = flank angle of the conical pile: best-fit line over the
    UPPER 2/3 of the flank (envelope z_top(r) with z_top >= z_peak/3), plus the
    repo's measure_repose_angle as an independent cross-check.

Verdict (two predeclared checks):
  (a) MONOTONIC: the steady-state repose angle must increase (non-decrease)
      with mu_roll across the sweep [0.0, 0.2, 0.4, 0.6, 0.8, 1.0];
  (b) REACHABILITY: there must exist a mu_roll in [0, 1] whose repose angle
      lies inside the Ai et al. 2011 clump band [25, 35] deg.
  rel_tol = 0.2 on the band-centre reference (30 deg): an angle inside
  [25, 35] is automatically within |angle-30|/30 <= 0.167 <= 0.2.

References:
  * clump band  -> 25-35 deg (Ai et al. 2011, Powder Technol. 213(1-2):1-9,
    Table 2 / Fig. 6); in-repo knowledge base docs/AUDIT_m15187_GAP-DEM-CLUMP.md
    registers the same 25-35 deg band (verification_status=WITHHELD for the
    external Crossref record, but the band is the registered decision anchor).
  * trend -> higher rolling resistance gives a steeper stable free-surface pile
    (Ai et al. 2011 Sec. 4; Luding 2008, Granular Matter 10:311).

One-command reproduction (full evidence set)::

    PYTHONPATH=src python3 benchmarks/DEM-CLUMP-REPOSE-CALIB-BAND/run.py \
        --all --out artifacts/DEM-CLUMP-REPOSE-CALIB-BAND

Every number in the report is read back from results.json / verdict.json
written by this script (no hand-typed values).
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
BENCH_DIR = Path(__file__).resolve().parent
CASE_PATH = BENCH_DIR / "case.json"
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
N_TARGET = 200             # clumps (spec n_particles)
SEED = 20261224            # spec seed
MU = 0.5                   # particle-particle sliding friction
MU_WALL = 0.5              # floor friction (spec mu_wall)
G = 9.81                   # m/s2
KN = 1.0e4                 # N/m (R2 fix: penetration ~3% of R at impact)
DT = 7.0e-6                # s (~0.05 * contact period at kn=1e4)
Q_TOL = 0.01               # m/s, quiescence gate (spec)
H_COL = 20.0 * D           # m, drop-column height (spec: >= 20 d)
Z0 = 7.5 * D               # m, column bottom above the floor (drop height)
FLOOR_HALF = 0.15          # m, floor half-extent (contains the spread pile)
SETTLE_CHUNK = 1000        # steps per quiescence probe
MIN_TAIL = 2000            # minimum settle steps before accepting quiescence
MAX_STEPS = 150000         # give-up cap (~1.05 s sim time)

MU_ROLL_SWEEP = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]   # spec sweep
CLUMP_BAND = (25.0, 35.0)                          # Ai et al. 2011 band [deg]
BAND_CENTRE = 0.5 * (CLUMP_BAND[0] + CLUMP_BAND[1])  # 30 deg
REL_TOL = 0.2

MISSION_ID = 35038
ROUND = 2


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
# One pour + settle + measure (single mu_roll point)
# ---------------------------------------------------------------------------
def run_case(mu_roll: float, seed: int, *, n_target: int = N_TARGET,
             quick: bool = False, save_positions: bool = False,
             max_steps: int = MAX_STEPS) -> dict:
    factory = make_dumbbell
    p0 = factory()
    if quick:
        n_target = min(n_target, 80)
    col = build_column(p0, n_target, seed, h_col=H_COL, z0=Z0)
    if not col["ok"]:
        return {"shape": "dumbbell", "seed": seed, "mu_roll": mu_roll,
                "angle_deg": None, "quiesced": False, "n_particles": 0,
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
    params = ContactParams(kn=KN, mu=MU, mu_roll=mu_roll,
                           rolling_model="coulomb", rolling_lever="com")
    sim = ClumpDEM(particles, pos, quats, obstacles=[floor],
                   params=params, dt=DT)
    t0 = time.time()
    # ---- drop + settle: quiescence-gated --------------------------------- #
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
    m_spec = measure_flank_upper23(sim.pos)
    m_repo = measure_repose_angle(sim.pos)
    wall_s = round(time.time() - t0, 1)
    out = {
        "shape": "dumbbell", "seed": int(seed), "n_particles": int(n),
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
        "mu": float(MU), "mu_wall": float(MU_WALL), "mu_roll": float(mu_roll),
        "rolling_model": "coulomb", "rolling_lever": "com",
    }
    if save_positions:
        out["positions"] = sim.pos.tolist()
    return out


# ---------------------------------------------------------------------------
# Verdict
# ---------------------------------------------------------------------------
def rel_error(got: float | None, ref: float) -> float | None:
    if got is None:
        return None
    return abs(got - ref) / abs(ref)


def build_verdict(rows: list[dict]) -> dict:
    """Monotonicity + reachability verdict from the mu_roll sweep rows."""
    # keep only measurable, quiesced, stable rows
    valid = [
        r for r in rows
        if r.get("angle_deg") is not None
        and r["quiesced"]
        and r["n_particles"] > 0
    ]
    sweep = sorted(valid, key=lambda r: r["mu_roll"])
    angles = [r["angle_deg"] for r in sweep]
    mu_rolls = [r["mu_roll"] for r in sweep]

    # ---- (a) monotonicity ------------------------------------------------ #
    monotonic = True
    max_decrease = 0.0
    for k in range(1, len(angles)):
        d = angles[k] - angles[k - 1]
        if d < -1e-9:
            monotonic = False
            max_decrease = min(max_decrease, d)
    # strict monotonic (each step up) vs non-decreasing: report both
    strictly_increasing = all(
        angles[k] > angles[k - 1] + 1e-9 for k in range(1, len(angles))
    ) if len(angles) > 1 else False

    # ---- (b) reachability ------------------------------------------------ #
    in_band = [
        (r["mu_roll"], r["angle_deg"])
        for r in sweep
        if CLUMP_BAND[0] <= r["angle_deg"] <= CLUMP_BAND[1]
    ]
    reachable = bool(in_band)
    # best-reaching point: angle closest to the band centre
    best = None
    if in_band:
        best = min(in_band, key=lambda t: abs(t[1] - BAND_CENTRE))
    best_angle = best[1] if best else None
    best_mu = best[0] if best else None
    err_centre = rel_error(best_angle, BAND_CENTRE)

    checks = {
        "repose_angle_monotonic_in_mu_roll": {
            "ref": 1.0, "unit": "dimensionless (trend)",
            "criterion": "repose angle must increase (non-decrease) with mu_roll",
            "pass": bool(monotonic),
            "strictly_increasing": bool(strictly_increasing),
            "max_decrease_deg": float(max_decrease) if max_decrease < 0 else 0.0,
            "n_points": len(angles),
            "angles_deg": angles,
            "mu_rolls": mu_rolls,
        },
        "repose_angle_clump_reachability": {
            "ref_band_deg": list(CLUMP_BAND),
            "ref_centre_deg": BAND_CENTRE,
            "criterion": "exists mu_roll in [0,1] with repose angle in [25,35] deg",
            "pass": bool(reachable),
            "best_mu_roll": best_mu,
            "best_angle_deg": best_angle,
            "rel_error_vs_centre": err_centre,
            "rel_tol": REL_TOL,
            "in_band_points": [(float(m), float(a)) for m, a in in_band],
            "n_points": len(valid),
        },
    }
    # per-point rel_error vs the band (for the report table)
    per_point = []
    for r in sweep:
        a = r["angle_deg"]
        per_point.append({
            "mu_roll": r["mu_roll"],
            "angle_deg": a,
            "in_band": bool(CLUMP_BAND[0] <= a <= CLUMP_BAND[1]),
            "rel_error_low": rel_error(a, CLUMP_BAND[0]),
            "rel_error_high": rel_error(a, CLUMP_BAND[1]),
            "quiesced": r["quiesced"],
            "n_particles": r["n_particles"],
            "steps": r["total_steps"],
            "wall_s": r["wall_seconds"],
            "angle_profile_deg": r["angle_profile_deg"],
        })

    passed = bool(monotonic and reachable)
    if passed:
        headline = (
            f"PASS mu_roll sweep is monotonic and reaches the Ai et al. 2011 "
            f"clump band: angle {best_angle:.2f} deg at mu_roll={best_mu} "
            f"lies in [25, 35] deg."
        )
        fail_stage = None
        failure_reason = None
    else:
        reasons = []
        if not monotonic:
            reasons.append(f"monotonicity FAIL (max decrease {max_decrease:.2f} deg)")
        if not reachable:
            reasons.append("reachability FAIL (no mu_roll in [0,1] reaches [25,35] deg)")
        headline = "FAIL " + "; ".join(reasons) + "."
        fail_stage = "monotonicity" if not monotonic else "reachability"
        failure_reason = "; ".join(reasons)

    return {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "case": "DEM-CLUMP-REPOSE-CALIB-BAND",
        "headline": headline,
        "verdict": "PASS" if passed else "FAIL",
        "ref": {
            "repose_angle_clump_band_low": {
                "value": CLUMP_BAND[0], "unit": "degrees",
                "source": "Ai et al. 2011, Powder Technology 213(1-2):1-9, Table 2 / Fig. 6 (clump band 25-35 deg)",
                "verification_status": "WITHHELD",
                "verification_note": "In-repo knowledge base docs/AUDIT_m15187_GAP-DEM-CLUMP.md registers the same 25-35 deg clump band; external Crossref record not independently resolved.",
            },
            "repose_angle_clump_band_high": {
                "value": CLUMP_BAND[1], "unit": "degrees",
                "source": "Ai et al. 2011, Powder Technology 213(1-2):1-9, Table 2 / Fig. 6 (clump band 25-35 deg)",
                "verification_status": "WITHHELD",
                "verification_note": "In-repo knowledge base docs/AUDIT_m15187_GAP-DEM-CLUMP.md registers the same 25-35 deg clump band; external Crossref record not independently resolved.",
            },
            "repose_angle_monotonic_in_mu_roll": {
                "value": 1.0, "unit": "dimensionless (trend)",
                "source": "DEM rolling-resistance mechanism (Ai et al. 2011 Sec. 4; Luding 2008, Granular Matter 10:311): higher rolling resistance -> steeper stable free-surface pile",
            },
        },
        "got": {
            "repose_angle_monotonic_in_mu_roll": bool(monotonic),
            "repose_angle_clump_reachability": bool(reachable),
            "best_reaching_angle_deg": best_angle,
            "best_reaching_mu_roll": best_mu,
            "sweep_angles_deg": angles,
            "sweep_mu_rolls": mu_rolls,
        },
        "rel_error": {
            "repose_angle_clump_reachability_vs_centre": err_centre,
            "per_point": per_point,
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "repose_angle_clump (reachability: exists mu_roll with angle in [25, 35] deg)",
        },
        "checks": checks,
        "fail_stage": fail_stage,
        "failure_reason": failure_reason,
        "repro_cmd": (
            "PYTHONPATH=src python3 benchmarks/DEM-CLUMP-REPOSE-CALIB-BAND/run.py "
            "--all --out artifacts/DEM-CLUMP-REPOSE-CALIB-BAND"
        ),
        "artifacts": [
            "benchmarks/DEM-CLUMP-REPOSE-CALIB-BAND/case.json",
            "benchmarks/DEM-CLUMP-REPOSE-CALIB-BAND/run.py",
            "benchmarks/DEM-CLUMP-REPOSE-CALIB-BAND/verdict.json",
        ],
        "notes": (
            "Sweep of the Coulomb/com rolling-resistance coefficient mu_roll "
            "over [0.0, 0.2, 0.4, 0.6, 0.8, 1.0] on a 200-clump narrow-tall "
            "drop-column pile (seed 20261224). Primary measurement = upper-2/3 "
            "conical flank fit; repo measure_repose_angle reported as cross-check."
        ),
    }


def _run_one(args_tuple):
    """Module-level worker for multiprocessing (picklable)."""
    mu, seed, n, quick, save, max_steps = args_tuple
    return run_case(mu, seed, n_target=n, quick=quick,
                    save_positions=save, max_steps=max_steps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mu-roll", type=float, default=None,
                    help="run a single mu_roll point (default: full sweep)")
    ap.add_argument("--mu-roll-index", type=int, default=None,
                    help="run the mu_roll point at this index of the spec sweep "
                         "(0..5 -> 0.0,0.2,0.4,0.6,0.8,1.0)")
    ap.add_argument("--all", action="store_true",
                    help="run the full 6-point sweep")
    ap.add_argument("--n", type=int, default=N_TARGET)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default="artifacts/DEM-CLUMP-REPOSE-CALIB-BAND")
    ap.add_argument("--quick", action="store_true",
                    help="reduced particle count (local smoke test)")
    ap.add_argument("--save-positions", action="store_true",
                    help="save final positions in results.json (field figure)")
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS,
                    help="give-up step cap (quick local tests)")
    ap.add_argument("--jobs", type=int, default=1,
                    help="run mu_roll points in parallel with this many workers")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mu_roll is not None:
        mu_rolls = [args.mu_roll]
    elif args.mu_roll_index is not None:
        if not (0 <= args.mu_roll_index < len(MU_ROLL_SWEEP)):
            raise SystemExit(f"mu_roll_index {args.mu_roll_index} out of range "
                             f"[0, {len(MU_ROLL_SWEEP)-1}]")
        mu_rolls = [MU_ROLL_SWEEP[args.mu_roll_index]]
    else:
        mu_rolls = MU_ROLL_SWEEP

    rows = []
    if args.jobs > 1 and len(mu_rolls) > 1:
        args_seed = args.seed
        args_n = args.n
        args_quick = args.quick
        args_save = args.save_positions
        args_max = args.max_steps
        tasks = [(mu, args_seed, args_n, args_quick, args_save, args_max)
                 for mu in mu_rolls]
        with mp.Pool(args.jobs) as pool:
            for mu, r in zip(mu_rolls, pool.imap(_run_one, tasks)):
                print(f"[{time.strftime('%H:%M:%S')}] mu_roll={mu} seed={args.seed} ...",
                      flush=True)
                print(f"  -> angle={r.get('angle_deg')} deg "
                      f"(quiesced={r['quiesced']}, n={r['n_particles']}, "
                      f"steps={r['total_steps']}, {r['wall_seconds']}s)", flush=True)
                rows.append(r)
    else:
        for mu in mu_rolls:
            print(f"[{time.strftime('%H:%M:%S')}] mu_roll={mu} seed={args.seed} ...",
                  flush=True)
            rows.append(run_case(mu, args.seed, n_target=args.n,
                                 quick=args.quick,
                                 save_positions=args.save_positions,
                                 max_steps=args.max_steps))
            r = rows[-1]
            print(f"  -> angle={r.get('angle_deg')} deg "
                  f"(quiesced={r['quiesced']}, n={r['n_particles']}, "
                  f"steps={r['total_steps']}, {r['wall_seconds']}s)", flush=True)

    v = build_verdict(rows)
    payload = {
        "mission_id": MISSION_ID,
        "case": "DEM-CLUMP-REPOSE-CALIB-BAND",
        "round": ROUND,
        "protocol": ("narrow tall drop column (height 20 d, width bisection) "
                     "released onto a rough plane; quiescence-gated settle; "
                     "upper-2/3 flank fit; coulomb/com rolling; mu_roll sweep"),
        "params": {
            "member_radius_m": R, "density_kg_m3": RHO,
            "n_target": args.n, "seed": args.seed,
            "column_height_m": H_COL, "drop_height_m": Z0,
            "static_friction": MU, "wall_friction": MU_WALL,
            "mu_roll_sweep": mu_rolls,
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
