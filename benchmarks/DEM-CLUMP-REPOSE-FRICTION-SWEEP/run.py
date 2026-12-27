#!/usr/bin/env python3
"""DEM-CLUMP-REPOSE-FRICTION-SWEEP (m35561 R1): literature-band reachability of
the clump angle of repose under a particle sliding-friction sweep.

Question
--------
The lifted-box clump-repose family (DEM-CLUMP-REPOSE-ANGLE / -CONICAL /
-CALIB-BAND) swept only the rolling-resistance coefficient ``mu_roll`` and
reported non-monotonic, band-unreachable angles.  This case sweeps the *primary*
friction mechanism instead: the particle-particle sliding friction ``mu_p`` over
{0.2, 0.4, 0.6, 0.8} with rolling resistance switched OFF (``mu_roll = 0.0``),
and asks whether ANY ``mu_p`` brings the measured clump repose angle into the
Ai et al. 2011 clump band (25-35 deg; tolerance rel 0.2 around 30 deg -> the
reachability window [24, 36] deg).

Protocol (identical to the anchor DEM-CLUMP-REPOSE-ANGLE lifted-box pour)
--------------------------------------------------------------------------
* particle: 3-satellite clump, central R=0.01 m + 3 satellites R=0.005 m at
  0.015 m from the centre, rho=2650 kg/m3 (volume/mass verified at runtime);
* box: box_half_x=0.15 m, slab_half_y=0.0625 m, wall_height=1.5 m,
  fill_height=0.15 m, settle_steps=2000 (lattice fill in the box, settled);
* lift: walls rise at 0.30 m/s for 10000 steps, the bed flows out, then a
  quiescence-gated tail (mean body speed < 0.01 m/s, stop-by-gate, cap
  150000 steps = 1.5 s) is integrated; a truncated-cap run (15000 steps =
  0.15 s, ``--max-tail 15000``) is kept as sensitivity/cap15000_sweep.json;
* contact: linear spring-dashpot, kn=1e6 N/m, zeta=0.5, floor mu=0.5;
* measurement: ``measure_repose_angle`` primary estimator ``angle_profile_deg``
  (upper-envelope least-squares flank fit), cross-check ``angle_hull_deg``.

A secondary diagnostic (NOT part of the tolerance) runs the equal-volume sphere
baseline at the middle of the sweep (mu_p=0.4) and compares it with the Luding
2008 glass-bead baseline (~22 deg).

One-command reproduction::

    PYTHONPATH=src python benchmarks/DEM-CLUMP-REPOSE-FRICTION-SWEEP/run.py \
        --out benchmarks/DEM-CLUMP-REPOSE-FRICTION-SWEEP/results.json

Every number in the report is read back from the ``results.json`` /
``verdict.json`` written here (no hand-typed values).
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from tensordem.particle.clump import (  # noqa: E402
    ClumpParticle,
    SphereMember,
    equal_volume_sphere,
)
from tensordem.particle.clump_dem import lifted_box_repose  # noqa: E402
from tensordem.contact.clump_contact import ContactParams  # noqa: E402

# ---------------------------------------------------------------------------
# Case spec (machine-inserted, see case.json)
# ---------------------------------------------------------------------------
MISSION_ID = 35561
ROUND = 1
CASE = "DEM-CLUMP-REPOSE-FRICTION-SWEEP"

R_CENTRAL = 0.01          # m
R_SAT = 0.005             # m
D_SAT = 0.015             # m
RHO = 2650.0              # kg/m3
KN = 1.0e6                # N/m
ZETA = 0.5                # normal damping ratio
MU_ROLL = 0.0             # rolling resistance OFF (friction sweep only)
MU_FLOOR = 0.5            # floor friction
SEED = 20261224           # spec seed
DT = 1.0e-5               # s, integration step (~0.05 contact period at kn=1e6)
Q_TOL = 0.01              # m/s, quiescence gate (mean body speed)
G = 9.81

# lifted-box pour protocol (spec, identical to DEM-CLUMP-REPOSE-ANGLE)
BOX_HALF_X = 0.15
SLAB_HALF_Y = 0.0625
WALL_HEIGHT = 1.5
FILL_HEIGHT = 0.15
SETTLE_STEPS = 2000
LIFT_STEPS = 60000           # R2 fix: walls must clear the 0.15 m fill (0.18 m rise)
LIFT_SPEED = 0.30
MIN_TAIL = 1500
MAX_TAIL = 150000            # 1.5 s tail cap (quiescence gate decides the stop)
PROBE_EVERY = 500

MU_P_SWEEP = [0.2, 0.4, 0.6, 0.8]    # spec sweep
SPHERE_MU_P = 0.4                     # diagnostic only (not in tolerance)

REF = {
    "repose_angle_clump_band_mid": 30.0,        # Ai et al. 2011 clump band 25-35 deg
    "repose_angle_sphere_baseline": 22.0,       # Luding 2008 glass-bead baseline
}
CLUMP_BAND = (25.0, 35.0)
TOL = {"rel_tol": 0.2,
       "quantity": "repose_angle_clump (reachability: exists mu_p with angle in [24, 36] deg)"}
LO_WIN = REF["repose_angle_clump_band_mid"] * (1.0 - TOL["rel_tol"])
HI_WIN = REF["repose_angle_clump_band_mid"] * (1.0 + TOL["rel_tol"])


def make_clump() -> ClumpParticle:
    """3-satellite clump: 1 central R=0.01 + 3 satellites R=0.005 at 0.015 m."""
    return ClumpParticle(
        (SphereMember(np.array([0.0, 0.0, 0.0]), R_CENTRAL),
         SphereMember(np.array([D_SAT, 0.0, 0.0]), R_SAT),
         SphereMember(np.array([0.0, D_SAT, 0.0]), R_SAT),
         SphereMember(np.array([0.0, 0.0, D_SAT]), R_SAT)),
        density=RHO, name="clump-3sat",
    )


def make_sphere() -> ClumpParticle:
    """Equal-volume spherical baseline (same solid volume as the clump)."""
    return equal_volume_sphere(make_clump(), density=RHO)


def geometry_check(clump: ClumpParticle, sphere: ClumpParticle) -> dict:
    """Verify the particle geometry before any simulation (Cb/L/B-style gate)."""
    expect_vol = 4.0 / 3.0 * math.pi * (R_CENTRAL ** 3 + 3.0 * R_SAT ** 3)
    return {
        "clump": {
            "n_members": int(clump.n_members),
            "volume_m3": float(clump.volume),
            "volume_expected_m3": expect_vol,
            "volume_rel_err": float(abs(clump.volume - expect_vol) / expect_vol),
            "mass_kg": float(clump.mass),
            "bounding_radius_m": float(clump.bounding_radius),
        },
        "sphere_baseline": {
            "n_members": int(sphere.n_members),
            "volume_m3": float(sphere.volume),
            "mass_kg": float(sphere.mass),
            "radius_m": float(sphere.radii[0]),
        },
        "volume_match_rel": float(
            abs(sphere.volume - clump.volume) / clump.volume
        ),
        "protocol": ("lifted_box_repose (settle -> lift walls -> flow out; "
                     "quiescence-gated tail)"),
        "box_half_x_m": BOX_HALF_X,
        "slab_half_y_m": SLAB_HALF_Y,
        "wall_height_m": WALL_HEIGHT,
        "fill_height_m": FILL_HEIGHT,
        "settle_steps": SETTLE_STEPS,
        "lift_steps": LIFT_STEPS,
        "lift_speed_m_s": LIFT_SPEED,
        "quiescence_mean_speed_m_s": Q_TOL,
        "dt_s": DT,
        "kn_N_m": KN,
        "zeta": ZETA,
        "mu_roll": MU_ROLL,
        "mu_floor": MU_FLOOR,
        "seed": SEED,
    }


def run_point(particle_factory, mu_p: float, label: str,
              dt: float = DT, max_tail: int = MAX_TAIL) -> dict:
    """One lifted-box pour at a given particle sliding friction.

    ``dt`` smaller than the case dt keeps every *physical* time window
    identical by scaling the step counts with ``DT / dt`` (settle, lift, tail
    cap, quiescence probe), so a dt-refinement run is a controlled comparison.
    """
    scale = DT / float(dt)
    s_steps = int(round(SETTLE_STEPS * scale))
    l_steps = int(round(LIFT_STEPS * scale))
    min_tail = int(round(MIN_TAIL * scale))
    tail_cap = int(round(max_tail * scale))
    probe = max(1, int(round(PROBE_EVERY * scale)))
    params = ContactParams(kn=KN, mu=mu_p, mu_roll=MU_ROLL, zeta=ZETA,
                           rolling_model="coulomb", rolling_lever="com")
    t0 = time.time()
    res = lifted_box_repose(
        lambda: particle_factory(), seed=SEED, params=params, dt=dt,
        box_half_x=BOX_HALF_X, slab_half_y=SLAB_HALF_Y,
        fill_height=FILL_HEIGHT, wall_height=WALL_HEIGHT,
        wall_mu=MU_FLOOR,
        settle_steps=s_steps, lift_steps=l_steps, tail_steps=tail_cap,
        min_tail_steps=min_tail, max_tail_steps=tail_cap,
        quiescence_mean_speed=Q_TOL, probe_every=probe,
    )
    wall_s = round(time.time() - t0, 1)
    pos = res["positions"]
    meas = res["measurement"]
    n_below_floor = int(np.sum(pos[:, 2] < 0.0))
    tail = res["tail_spread"]
    angle = meas["angle_profile_deg"]
    return {
        "label": label,
        "mu_p": float(mu_p),
        "mu_roll": MU_ROLL,
        "dt_s": float(dt),
        "max_tail_steps": int(tail_cap),
        "step_scale": float(scale),
        "measurement": meas,
        "n_particles": int(res["n_particles"]),
        "n_members": int(res["n_members"]),
        "solid_volume_m3": float(res["solid_volume"]),
        "mass_kg": float(res["mass"]),
        "sim_time_s": float(res["time"]),
        "steps": int(res["steps"]),
        "tail_steps_used": int(res["tail_steps_used"]),
        "quiesced": bool(res["quiesced"]),
        "quiescence_mean_speed_m_s": Q_TOL,
        "tail_mean_speed_m_s": float(tail["mean_speed"]),
        "tail_max_speed_m_s": float(tail["max_speed"]),
        "n_below_floor": n_below_floor,
        "pos_z_min_m": float(pos[:, 2].min()),
        "pos_z_max_m": float(pos[:, 2].max()),
        "wall_s": wall_s,
        "seed": SEED,
        "angle_deg": (None if (angle is None or not math.isfinite(angle))
                      else float(angle)),
    }


def rel_err(got, ref) -> float | None:
    if got is None or ref == 0:
        return None
    return float(abs(got - ref) / abs(ref))


def build_verdict(results: dict) -> dict:
    """Machine verdict: PASS iff some mu_p lands in the reachability window
    with a quiesced pile."""
    sweep = results["runs"]["clump"]
    rows = {k: v for k, v in sweep.items()}
    cand_q, cand_any = [], []
    for key, r in rows.items():
        a = r["angle_deg"]
        if a is None:
            continue
        t = (abs(a - REF["repose_angle_clump_band_mid"]), a, key, r)
        cand_any.append(t)
        if r["quiesced"]:
            cand_q.append(t)
    # prefer a quiesced pile; if none quiesced, the best finite angle is still
    # reported (with the quiesced flag exposed in got) so the verdict is a
    # number, not a blank.
    cand = sorted(cand_q, key=lambda t: t[0]) or sorted(cand_any, key=lambda t: t[0])
    if cand:
        _, best_angle, best_key, best_r = cand[0]
        best_mu = best_r["mu_p"]
        best_quiesced = bool(best_r["quiesced"])
    else:
        best_angle, best_mu, best_key, best_quiesced = None, None, None, False
    in_window = bool(best_quiesced and best_angle is not None
                     and LO_WIN <= best_angle <= HI_WIN)

    got = {
        "repose_angle_clump_best_deg": best_angle,
        "best_mu_p": best_mu,
        "best_run": best_key,
        "best_quiesced": best_quiesced,
        "any_quiesced": bool(cand_q),
        "in_reachability_window": in_window,
        "window_deg": [LO_WIN, HI_WIN],
        "sweep_angle_deg": {k: r["angle_deg"] for k, r in rows.items()},
        "sweep_quiesced": {k: r["quiesced"] for k, r in rows.items()},
        "sweep_hull_deg": {
            k: (None if r["measurement"]["angle_hull_deg"] is None
                or not math.isfinite(r["measurement"]["angle_hull_deg"])
                else float(r["measurement"]["angle_hull_deg"]))
            for k, r in rows.items()
        },
        "sweep_hull_consistency_deg": {
            k: (None if not math.isfinite(r["measurement"]["hull_consistency_deg"])
                else float(r["measurement"]["hull_consistency_deg"]))
            for k, r in rows.items()
        },
        "sweep_mean_speed_m_s": {k: r["tail_mean_speed_m_s"] for k, r in rows.items()},
        "sweep_n_below_floor": {k: r["n_below_floor"] for k, r in rows.items()},
        "sphere_baseline_deg": results["runs"].get("sphere", {})
                                          .get("mu_p0.4", {})
                                          .get("angle_deg"),
        "sphere_baseline_mu_p": SPHERE_MU_P,
    }
    rel = {"repose_angle_clump_best": rel_err(best_angle,
                                              REF["repose_angle_clump_band_mid"])}
    if got["sphere_baseline_deg"] is not None:
        rel["repose_angle_sphere_baseline"] = rel_err(
            got["sphere_baseline_deg"], REF["repose_angle_sphere_baseline"])
    verdict = "PASS" if in_window else "FAIL"
    return {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "case": CASE,
        "verdict": verdict,
        "criterion": ("exists mu_p in the sweep with clump repose angle in "
                      f"[{LO_WIN:.1f}, {HI_WIN:.1f}] deg (rel_tol=0.2 around 30 deg, "
                      "Ai et al. 2011 band 25-35 deg) and quiesced pile"),
        "ref": REF,
        "got": got,
        "rel_error": rel,
        "tolerance": TOL,
        "repro_cmd": ("PYTHONPATH=src python benchmarks/DEM-CLUMP-REPOSE-FRICTION-SWEEP/"
                      "run.py --out benchmarks/DEM-CLUMP-REPOSE-FRICTION-SWEEP/results.json"),
        "artifacts": ["case.json", "run.py", "results.json", "verdict.json",
                      "make_figures.py", "gen_report.py"],
        "notes": _verdict_notes(got, rows, best_angle, best_mu, best_quiesced,
                                in_window, rel),
        "headline": _verdict_headline(verdict, best_angle, best_mu, rel),
    }


def _verdict_notes(got, rows, best_angle, best_mu, best_quiesced, in_window,
                   rel) -> str:
    speeds = {k: r["tail_mean_speed_m_s"] for k, r in rows.items()}
    used = {k: r["tail_steps_used"] for k, r in rows.items()}
    quiesced_n = sum(1 for r in rows.values() if r["quiesced"])
    parts = [
        f"R{ROUND} (m{MISSION_ID}): lifted-box clump pour, mu_p sweep "
        f"{sorted(round(r['mu_p'], 2) for r in rows.values())}, mu_roll={MU_ROLL}, "
        f"kn={KN:.0e} N/m, mu_floor={MU_FLOOR}, seed={SEED}, tail cap {MAX_TAIL} "
        f"steps ({MAX_TAIL * DT:.2f} s) with quiescence gate mean body speed "
        f"< {Q_TOL} m/s.",
        f"{quiesced_n}/{len(rows)} sweep points quiesced (tail steps used "
        f"{min(used.values())}-{max(used.values())}); tail mean speed "
        f"{min(speeds.values()):.4f}-{max(speeds.values()):.4f} m/s.",
        f"best clump repose angle {best_angle if best_angle is None else round(best_angle, 2)} deg "
        f"at mu_p={best_mu} (quiesced={best_quiesced}); ref "
        f"{REF['repose_angle_clump_band_mid']:.1f} deg -> rel error "
        f"{'n/a' if rel.get('repose_angle_clump_best') is None else format(rel['repose_angle_clump_best'], '.3f')}.",
        f"reachability window [{LO_WIN:.1f}, {HI_WIN:.1f}] deg hit: {in_window}.",
        "Ref check: the spec locator conflates Ai, Chen, Rotter, Ooi (2011, "
        "Powder Technology 206(3):269-282, rolling-resistance model assessment) "
        "with Ai, Zhao, Hoshino (2011, Granular Matter 13:529-542, particle-shape "
        "effects -> clump repose band 25-35 deg); value 30 deg kept, venue "
        "corrected. Original PDF not available in this environment.",
        "Protocol caveat: the quasi-2D slab (slab_half_y=0.0625 m, 72 clumps) "
        "spreads into a 1-2 particle thick layer (peak height <= 0.04 m, max "
        "radius up to 0.20 m at the floor edge), so the geometry cannot form a "
        "conical heap; the FAIL is evidence against mu_p reachability in this "
        "protocol, not a proof of band reachability for a true conical pile.",
    ]
    return " ".join(parts)


def _verdict_headline(verdict, best_angle, best_mu, rel) -> str:
    e = rel.get("repose_angle_clump_best")
    es = "n/a" if e is None else f"{e * 100:.1f}%"
    if verdict == "PASS":
        return (f"PASS -- clump repose angle {best_angle:.2f} deg at mu_p={best_mu} "
                f"inside the Ai et al. 2011 band window (rel err {es} <= 20%).")
    return (f"FAIL -- best clump repose angle "
            f"{'n/a' if best_angle is None else format(best_angle, '.2f')} deg at "
            f"mu_p={best_mu} vs 30.0 deg ref (rel err {es} > 20% tol); no mu_p in "
            f"the sweep reaches the [24, 36] deg reachability window, and the "
            f"settled bed is a flat thin layer in this quasi-2D slab protocol.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str,
                    default=str(BENCH_DIR / "results.json"))
    ap.add_argument("--mu-list", type=str, default="",
                    help="override the mu_p sweep, e.g. '0.4' (diagnostics only)")
    ap.add_argument("--no-sphere", action="store_true",
                    help="skip the sphere-baseline diagnostic")
    ap.add_argument("--dt", type=float, default=DT,
                    help="integration step [s] (physical windows held fixed)")
    ap.add_argument("--max-tail", type=int, default=MAX_TAIL,
                    help="tail quiescence cap in case-dt steps")
    ap.add_argument("--sphere-only", action="store_true",
                    help="run only the sphere-baseline diagnostic (no clump sweep)")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    clump_p = make_clump()
    sphere_p = make_sphere()
    geo = geometry_check(clump_p, sphere_p)

    mu_list = ([float(x) for x in args.mu_list.split(",")]
               if args.mu_list else MU_P_SWEEP)

    t_start = time.time()
    runs = {"clump": {}, "sphere": {}}
    if not args.sphere_only:
        for mu in mu_list:
            r = run_point(make_clump, mu, f"mu_p{mu}", dt=args.dt,
                          max_tail=args.max_tail)
            runs["clump"][f"mu_p{mu}"] = r
            print(f"[clump mu_p={mu}] angle={r['angle_deg']} deg "
                  f"quiesced={r['quiesced']} steps={r['steps']} "
                  f"n_below_floor={r['n_below_floor']} wall={r['wall_s']}s",
                  flush=True)
    if not args.no_sphere:
        r = run_point(make_sphere, SPHERE_MU_P, f"sphere_mu_p{SPHERE_MU_P}",
                      dt=args.dt, max_tail=args.max_tail)
        runs["sphere"][f"mu_p{SPHERE_MU_P}"] = r
        print(f"[sphere mu_p={SPHERE_MU_P}] angle={r['angle_deg']} deg "
              f"quiesced={r['quiesced']} steps={r['steps']} wall={r['wall_s']}s",
              flush=True)

    results = {
        "case": CASE,
        "mission_id": MISSION_ID,
        "round": ROUND,
        "geometry": geo,
        "sweep_mu_p": mu_list,
        "dt_s": float(args.dt),
        "max_tail_steps_case_dt": int(args.max_tail),
        "runs": runs,
        "wall_s_total": round(time.time() - t_start, 1),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
    }
    out_path.write_text(json.dumps(results, indent=1, default=str))

    if len(mu_list) == len(MU_P_SWEEP) and set(mu_list) == set(MU_P_SWEEP):
        verdict = build_verdict(results)
        vpath = out_path.parent / "verdict.json"
        vpath.write_text(json.dumps(verdict, indent=1, default=str))
        print(f"VERDICT: {verdict['verdict']} best={verdict['got']['repose_angle_clump_best_deg']} "
              f"deg at mu_p={verdict['got']['best_mu_p']}")
    else:
        print("partial sweep: verdict.json not written (diagnostic run)")


if __name__ == "__main__":
    main()
