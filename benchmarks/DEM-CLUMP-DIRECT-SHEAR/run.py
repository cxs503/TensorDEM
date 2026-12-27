#!/usr/bin/env python
"""DEM-CLUMP-DIRECT-SHEAR -- direct-shear calibration with 2-sphere dumbbell clumps.

Device
------
A direct-shear box (rough base + frictionless side walls + stress-servo top
platen) filled with rigid 2-sphere dumbbell clumps (R=5 mm, 2 mm surface gap,
rho=2500).  The platen is dragged in +x at ``shear_velocity`` while a load
servo holds the normal stress at ``sigma_n``; the macroscopic friction
``mu_macro = tau/sigma_n`` is read from the steady part of the shear window and
compared to the target particle friction ``mu_p``.

Headline quantity
-----------------
``ratio = mu_macro / mu_p`` vs the calibration identity ``ref = 1.0``
(Yoon 2007), ``rel_tol = 10 %``.  The sphere direct-shear (same box, 390
spheres, mu_p=0.5, sigma_n=4000) measured mu_macro=0.4193 -> ratio 0.839 and
failed the 10 % gate at 10.3 %; the clump case tests whether the extra
interlocking brings the ratio back to within 10 % of 1.

Engine
------
Reuses ``tensordem.particle.clump_dem.ClumpDEM`` (rigid multi-sphere DEM,
KD-tree narrow phase, Cundall-Strack friction, rolling resistance) with
``BoxObstacle`` walls.  The load servo and the traction read-out are implemented
here on top of the engine's per-step contact output (``last_contacts`` now
carries the tangential force ``ft`` -- see the m35562 engine note).

Spec correction (documented in case.json)
-----------------------------------------
The machine-ingested spec lists ``n_particles = 390`` (copied from the 390-
sphere reference bed).  390 elongated dumbbells would need a packing fraction
of 0.997 -- impossible.  We fill the box with the maximum non-overlapping
x-aligned lattice (126 clumps, 7-layer bed, top at 70 mm), which keeps the bed
geometry comparable to the sphere reference.

Usage
-----
    PYTHONPATH=src python benchmarks/DEM-CLUMP-DIRECT-SHEAR/run.py            # full ladder
    PYTHONPATH=src python benchmarks/DEM-CLUMP-DIRECT-SHEAR/run.py --quick    # headline point
    PYTHONPATH=src python benchmarks/DEM-CLUMP-DIRECT-SHEAR/run.py --mu 0.5 --sigma 4000
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

BENCHMARK_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(BENCHMARK_DIR, "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np  # noqa: E402

from tensordem.particle.clump import (  # noqa: E402
    ClumpParticle,
    SphereMember,
    quat_to_matrix,
)
from tensordem.particle.clump_dem import ClumpDEM  # noqa: E402
from tensordem.contact.clump_contact import BoxObstacle, ContactParams  # noqa: E402

CASE_PATH = os.path.join(BENCHMARK_DIR, "case.json")
ARTIFACTS_DIR = os.path.join(BENCHMARK_DIR, "artifacts")
VERDICT_PATH = os.path.join(BENCHMARK_DIR, "verdict.json")

MISSION_ID = "m35562"
ROUND = 1

# clump geometry (SI)
R = 0.005            # member sphere radius [m]
GAP = 0.002          # surface-to-surface gap [m]
RHO = 2500.0         # density [kg/m^3]
OFF = R + GAP / 2.0  # member centre offset from clump COM [m] (= 6 mm)


def load_case(path=None):
    with open(path or CASE_PATH) as fh:
        return json.load(fh)


def make_particle():
    """The 2-sphere dumbbell: members at +/-OFF on the body x axis."""
    return ClumpParticle(
        members=(SphereMember(np.array([-OFF, 0.0, 0.0]), R),
                 SphereMember(np.array([+OFF, 0.0, 0.0]), R)),
        density=RHO,
        name="dumbbell-2s",
    )


def place_clumps(box, seed, n_x=3, n_y=6, n_z=7):
    """Non-overlapping x-aligned lattice fill of the box.

    x-centres at 11/33/55 mm (3 columns, 22 mm pitch = clump length),
    y-centres at 5..55 mm (6 rows, 10 mm pitch = clump width),
    z-centres at 5..65 mm (7 layers, 10 mm pitch).  Members just touch
    (min centre distance 2R) -- a clean, non-overlapping initial state.
    A tiny deterministic position jitter breaks the lattice symmetry.
    """
    box = np.asarray(box, dtype=float)
    xs = np.array([11.0, 33.0, 55.0]) * 1e-3
    ys = np.linspace(5.0, 5.0 + (n_y - 1) * 10.0, n_y) * 1e-3
    zs = np.linspace(5.0, 5.0 + (n_z - 1) * 10.0, n_z) * 1e-3
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)
    rng = np.random.default_rng(seed)
    grid = grid + rng.normal(scale=1e-5, size=grid.shape)
    # x-aligned: identity quaternions
    quats = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (len(grid), 1))
    return grid, quats


def build_obstacles(box, bed_top, mu_p, platen_clearance=0.0005):
    """Floor (rough), 4 side walls (frictionless), top platen (rough).

    Returns ``(obstacles, platen, platen_idx)``.  The platen is a thin box
    parked ``platen_clearance`` above the bed; its velocity is driven by the
    servo (z) and the shear (x).
    """
    bx, by, bz = (float(v) for v in box)
    cx, cy = bx / 2.0, by / 2.0
    t = 0.002  # wall / floor / platen half-thickness
    floor = BoxObstacle(center=(cx, cy, -t), half=(bx / 2 + 0.01, by / 2 + 0.01, t),
                        mu=mu_p, name="floor")
    x_lo = BoxObstacle(center=(-t, cy, bz / 2), half=(t, by / 2 + 0.01, bz / 2 + 0.01),
                       mu=0.0, name="x_lo")
    x_hi = BoxObstacle(center=(bx + t, cy, bz / 2), half=(t, by / 2 + 0.01, bz / 2 + 0.01),
                       mu=0.0, name="x_hi")
    y_lo = BoxObstacle(center=(cx, -t, bz / 2), half=(bx / 2 + 0.01, t, bz / 2 + 0.01),
                       mu=0.0, name="y_lo")
    y_hi = BoxObstacle(center=(cx, by + t, bz / 2), half=(bx / 2 + 0.01, t, bz / 2 + 0.01),
                       mu=0.0, name="y_hi")
    # platen: 3 mm inside the side walls so it never rubs them while shearing
    m = 0.003
    zc = bed_top + platen_clearance + t
    platen = BoxObstacle(center=(cx, cy, zc), half=(bx / 2 - m, by / 2 - m, t),
                         mu=mu_p, name="platen")
    obstacles = [floor, x_lo, x_hi, y_lo, y_hi, platen]
    return obstacles, platen, len(obstacles) - 1


def _snapshot(sim):
    return {
        "pos": sim.pos.copy(),
        "quat": sim.quat.copy(),
        "vel": sim.vel.copy(),
        "omega": sim.omega.copy(),
    }


def _restore(sim, snap):
    sim.pos[:] = snap["pos"]
    sim.quat[:] = snap["quat"]
    sim.vel[:] = snap["vel"]
    sim.omega[:] = snap["omega"]


def prepare_bed(particle, box, p, seed):
    """Lattice fill -> undamped collapse -> strongly-damped settle.

    Mirrors the sphere direct-shear bed prep (m30521): a FIXED number of
    collapse steps (deterministic) followed by a short overdamped settle that
    converges the bed to the unique quasi-static packing.
    """
    dt = p["dt"]
    pos, quats = place_clumps(box, seed)
    n = len(pos)
    obstacles, platen, platen_idx = build_obstacles(box, 0.0, p["mu_p_target"])
    # park the platen well above the bed during prep (no contact)
    platen.center = np.array([box[0] / 2, box[1] / 2, box[2] + 0.02])
    params = ContactParams(kn=p["kn"], kt_ratio=p["kt_ratio"],
                           zeta=_zeta_from_restitution(p["restitution"]),
                           mu=p["mu_p_target"], mu_roll=p["mu_rolling"])
    parts = [make_particle() for _ in range(n)]
    sim = ClumpDEM(parts, pos, quats, obstacles=obstacles, params=params, dt=dt)

    # phase 1: undamped collapse, FIXED steps (deterministic)
    n_collapse = max(int(round(p["settle_collapse_time"] / dt)), 100)
    for _ in range(n_collapse):
        sim.step()
    # phase 2: strongly-damped settle, FIXED steps
    n_settle = max(int(round(25.0 * p["settle_damping_time"] / dt)), 200)
    damp = math.exp(-dt / p["settle_damping_time"])
    for _ in range(n_settle):
        sim.step()
        sim.vel *= damp
        sim.omega *= damp

    bed_top = float(np.max(sim.pos[:, 2]) + R)
    area = box[0] * box[1]
    vol = n * particle.volume
    snap = _snapshot(sim)
    return {
        "snap": snap,
        "n_particles": n,
        "steps": int(sim.step_count),
        "bed_top": bed_top,
        "packing_fraction": float(vol / (area * max(bed_top, 1e-12))),
        "volume": float(vol),
    }


def _zeta_from_restitution(e):
    e = max(min(float(e), 1.0 - 1e-12), 1e-6)
    ln_e = math.log(e)
    return abs(ln_e) / math.sqrt(math.pi ** 2 + ln_e ** 2)


def _steady(hist, frac=0.5):
    """Mean + SEM over the last ``frac`` of the history (steady window)."""
    h = np.asarray(hist, dtype=float)
    h = h[np.isfinite(h)]
    if len(h) == 0:
        return {"mean": float("nan"), "sem": float("nan")}
    k = max(1, int(round(len(h) * frac)))
    w = h[-k:]
    sem = float(w.std(ddof=1) / math.sqrt(len(w))) if len(w) > 1 else 0.0
    return {"mean": float(w.mean()), "sem": sem}


def _drift_rel(hist, frac=0.5):
    """Relative drift of the last ``frac`` window (linear-fit slope / mean)."""
    h = np.asarray(hist, dtype=float)
    h = h[np.isfinite(h)]
    if len(h) < 4:
        return float("nan")
    k = max(4, int(round(len(h) * frac)))
    w = h[-k:]
    x = np.arange(len(w), dtype=float)
    slope = float(np.polyfit(x, w, 1)[0])
    mean = float(w.mean())
    if mean == 0 or mean != mean:
        return float("nan")
    return slope * len(w) / mean


def run_point(tag, p, mu_p, sigma_n, bed, case=None):
    """One (mu_p, sigma_n) point from the shared prepared bed.

    Consolidate under the load servo to ``sigma_n``, then shear the platen in
    +x at ``shear_velocity`` until the strain target (or stationarity).  Returns
    a record with the measured traction pair and the gate outcomes.
    """
    box = np.asarray(p["box"], dtype=float)
    dt = p["dt"]
    area = box[0] * box[1]
    n_target = sigma_n * area

    pos0 = bed["snap"]["pos"]
    n = len(pos0)
    params = ContactParams(kn=p["kn"], kt_ratio=p["kt_ratio"],
                           zeta=_zeta_from_restitution(p["restitution"]),
                           mu=mu_p, mu_roll=p["mu_rolling"])
    obstacles, platen, platen_idx = build_obstacles(box, bed["bed_top"], mu_p)
    parts = [make_particle() for _ in range(n)]
    sim = ClumpDEM(parts, bed["snap"]["pos"].copy(), bed["snap"]["quat"].copy(),
                   obstacles=obstacles, params=params, dt=dt)
    sim.vel[:] = bed["snap"]["vel"]
    sim.omega[:] = bed["snap"]["omega"]

    plate_mass = p["servo_plate_mass_frac"] * (n * make_particle().mass)
    tau_servo = p["servo_damping_time"]
    v_limit = p["servo_v_limit"]
    vz = 0.0
    plate_kind = 1 + platen_idx
    shear_v = p["shear_velocity"]
    bed_height = max(bed["bed_top"], 1e-3)

    def step_once(drive_x):
        nonlocal vz
        c = sim.step()
        pm = c["kind"] == plate_kind
        fn = c["fn"][pm]
        ft = c["ft"][pm]
        n_meas = float(fn.sum()) if len(fn) else 0.0
        fx = float(ft[:, 0].sum()) if len(ft) else 0.0
        # servo on the platen normal stress (load control).  The bed creep
        # velocity is the mean z-velocity of the *bodies* carrying the platen
        # (a clump can present two member contacts, so the contact mask is not
        # a particle mask).
        bodies = c["body_i"][pm]
        v_bed = float(sim.vel[bodies, 2].mean()) if len(bodies) else 0.0
        deficit = n_target - n_meas
        vz -= deficit / plate_mass * dt
        vz -= (vz - v_bed) * (1.0 - math.exp(-dt / tau_servo))
        vz = float(np.clip(vz, -v_limit, v_limit))
        platen.velocity = np.array([shear_v if drive_x else 0.0, 0.0, vz])
        return fx / area, n_meas / area

    # ---- consolidation: servo to sigma_n (platen parked, no shear) --------
    n_consol = max(int(round(p["consol_time"] / dt)), 50)
    for _ in range(n_consol):
        step_once(drive_x=False)
    sigma_consol = None
    c = sim.last_contacts
    pm = c["kind"] == plate_kind
    sigma_consol = float(c["fn"][pm].sum()) / area if pm.any() else float("nan")

    # ---- shear: drive +x, servo holds sigma_n -----------------------------
    n_shear = max(int(round(p["shear_strain_target"] * bed_height / shear_v / dt)), 100)
    n_shear_max = max(int(round(p["shear_strain_max"] * bed_height / shear_v / dt)), n_shear)
    sample_every = int(p["sample_every"])
    tau_hist, sig_hist, disp_hist = [], [], []
    platen_z_hist, bedtop_hist = [], []
    shear_stop_reason = "reached shear_strain_target"
    disp = 0.0
    for k in range(n_shear_max):
        tau, sigma = step_once(drive_x=True)
        disp += shear_v * dt
        if k % sample_every == 0:
            tau_hist.append(tau)
            sig_hist.append(sigma)
            disp_hist.append(disp / bed_height)
            platen_z_hist.append(float(platen.center[2]))
            bedtop_hist.append(float(np.max(sim.pos[:, 2]) + R))
        if (p.get("stationarity_stop") and k >= n_shear - 1
                and (k - (n_shear - 1)) % max(int(p["stationarity_check_every"]), 1) == 0):
            drift = _drift_rel(tau_hist)
            if drift == drift and abs(drift) <= p["stationarity_tol"]:
                shear_stop_reason = ("traction stationary at gamma = %.3f "
                                     "(drift_rel = %.4f)" % (disp / bed_height, drift))
                break

    # final bed state (for the shear-band field plot): positions + velocities
    bed_final = {
        "pos": [[float(v) for v in row] for row in sim.pos],
        "vel": [[float(v) for v in row] for row in sim.vel],
        "quat": [[float(v) for v in row] for row in sim.quat],
    }

    tau_s = _steady(tau_hist)
    sig_s = _steady(sig_hist)
    mu_macro = tau_s["mean"] / sig_s["mean"] if sig_s["mean"] > 0 else float("nan")
    drift_rel = _drift_rel(tau_hist)
    ratio = mu_macro / mu_p if mu_macro == mu_macro and mu_p else float("nan")

    # ---- gates -------------------------------------------------------------
    reasons = []
    g1 = sig_s["mean"] >= 0.5 * sigma_n
    if not g1:
        reasons.append("G1 validity: sigma = %.0f Pa < 0.5*target" % sig_s["mean"])
    g2 = (drift_rel != drift_rel) or (abs(drift_rel) <= p["stationarity_tol"])
    if not g2:
        reasons.append("G2 stationarity: |drift_rel| = %.3f > %.3f"
                       % (abs(drift_rel), p["stationarity_tol"]))
    n_layers = bed["bed_top"] / (2 * R)
    g3 = n_layers >= 3.0
    if not g3:
        reasons.append("G3 bulkness: bed %.1f layers < 3" % n_layers)
    usable = bool(g1 and g2 and g3)

    rec = {
        "tag": tag,
        "case": {
            "mu_p": mu_p,
            "sigma_target_pa": float(sigma_n),
            "kn": p["kn"],
            "kt_ratio": p["kt_ratio"],
            "restitution": p["restitution"],
            "mu_rolling": p["mu_rolling"],
            "shear_velocity": shear_v,
            "timestep_s": dt,
            "shear_strain_target": p["shear_strain_target"],
            "shear_strain_reached": float(disp / bed_height),
            "shear_stop_reason": shear_stop_reason,
            "n_particles": n,
            "bed_top_m": bed["bed_top"],
            "bed_layers": float(n_layers),
            "packing_fraction": bed["packing_fraction"],
        },
        "level": {
            "sigma_pa": sig_s["mean"],
            "sigma_sem_pa": sig_s["sem"],
            "sigma_rel_err": float(sig_s["mean"] / sigma_n - 1.0) if sigma_n else float("nan"),
            "consolidation_sigma_pa": sigma_consol,
            "tau_pa": tau_s["mean"],
            "tau_sem_pa": tau_s["sem"],
            "mu_macro": mu_macro,
            "mu_over_mu_p": ratio,
            "drift_rel": drift_rel,
            "g1_validity": bool(g1),
            "g2_stationarity": bool(g2),
            "g3_bulkness": bool(g3),
            "usable": usable,
            "reject_reasons": reasons,
        },
        "history": {
            "tau": tau_hist,
            "sigma": sig_hist,
            "disp": disp_hist,
            "platen_z": platen_z_hist,
            "bed_top": bedtop_hist,
        },
        "bed_final": bed_final,
        "total_steps": int(sim.step_count),
    }
    return rec


def benchmark_row(rec, ref_ratio, tol):
    got = rec["level"]["mu_over_mu_p"]
    err = (got / ref_ratio - 1.0) if got == got else float("nan")
    return {
        "quantity": "mu_macro_vs_mu_p (calibration identity)",
        "case": {"mu_p": rec["case"]["mu_p"], "sigma_n_pa": rec["case"]["sigma_target_pa"]},
        "ref": ref_ratio,
        "got": got,
        "mu_macro": rec["level"]["mu_macro"],
        "abs_rel_error": abs(err) if err == err else float("nan"),
        "signed_rel_error": err,
        "tolerance": tol,
        "within_tolerance": bool(err == err and abs(err) <= tol),
        "usable": rec["level"]["usable"],
        "pass": bool(rec["level"]["usable"] and err == err and abs(err) <= tol),
    }


def main():
    ap = argparse.ArgumentParser(description="DEM-CLUMP-DIRECT-SHEAR benchmark (m35562)")
    ap.add_argument("--quick", action="store_true", help="headline point only")
    ap.add_argument("--mu", type=float, default=None)
    ap.add_argument("--sigma", type=float, default=None)
    ap.add_argument("--case", type=str, default=None)
    ap.add_argument("--out-dir", type=str, default=None)
    args = ap.parse_args()

    global ARTIFACTS_DIR, VERDICT_PATH
    if args.out_dir:
        ARTIFACTS_DIR = os.path.join(args.out_dir, "artifacts")
        VERDICT_PATH = os.path.join(args.out_dir, "verdict.json")
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    case = load_case(args.case)
    p = dict(case["params"])
    p.update(case["protocol_knots_not_in_spec"])
    ref_entry = case["ref"][0]
    ref_ratio = float(ref_entry["value"])
    tol = float(case["tolerance"]["rel_tol"])
    hl = case["protocol_knots_not_in_spec"]["headline_point"]

    t0 = time.time()
    particle = make_particle()
    bed = prepare_bed(particle, p["box"], p, p["seed"])
    t_bed = time.time() - t0
    print("[bed] n=%d top=%.4f m pf=%.3f steps=%d (%.1f s)"
          % (bed["n_particles"], bed["bed_top"], bed["packing_fraction"],
             bed["steps"], t_bed))

    if args.quick or (args.mu is not None and args.sigma is not None):
        mu = args.mu if args.mu is not None else hl["mu_p"]
        sigma = args.sigma if args.sigma is not None else hl["sigma_n_pa"]
        jobs = [(mu, float(sigma))]
    else:
        jobs = [(mu, float(hl["sigma_n_pa"])) for mu in p["mu_p_ladder"]]
        jobs += [(hl["mu_p"], float(s)) for s in p["sigma_n_levels_Pa"]
                 if float(s) != float(hl["sigma_n_pa"])]

    rows, recs = [], []
    for (mu, sigma) in jobs:
        tag = "mu%.1f_sigma%g" % (mu, sigma)
        t1 = time.time()
        rec = run_point(tag, p, mu, sigma, bed)
        rec["secs"] = round(time.time() - t1, 1)
        recs.append(rec)
        row = benchmark_row(rec, ref_ratio, tol)
        rows.append(row)
        with open(os.path.join(ARTIFACTS_DIR, tag + ".json"), "w") as fh:
            json.dump(rec, fh, indent=2)
        print("[%s] mu_macro=%.4f ratio=%.4f usable=%s (%.1f s)"
              % (tag, rec["level"]["mu_macro"], rec["level"]["mu_over_mu_p"],
                 rec["level"]["usable"], rec["secs"]))

    # headline = the spec's (mu_p_target, sigma_n) point
    hl_row = next(r for r in rows
                  if r["case"]["mu_p"] == hl["mu_p"]
                  and r["case"]["sigma_n_pa"] == float(hl["sigma_n_pa"]))
    verdict = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": "PASS" if hl_row["pass"] else "FAIL",
        "ref": {
            "mu_macro_vs_mu_p": ref_ratio,
            "source": ref_entry["source"],
            "locator": ref_entry["locator"],
        },
        "got": {
            "mu_macro": hl_row["mu_macro"],
            "mu_macro_vs_mu_p": hl_row["got"],
            "sigma_pa": next(r["level"]["sigma_pa"] for r in recs
                             if r["case"]["mu_p"] == hl["mu_p"]
                             and r["case"]["sigma_target_pa"] == float(hl["sigma_n_pa"])),
            "tau_pa": next(r["level"]["tau_pa"] for r in recs
                           if r["case"]["mu_p"] == hl["mu_p"]
                           and r["case"]["sigma_target_pa"] == float(hl["sigma_n_pa"])),
            "usable": hl_row["usable"],
        },
        "rel_error": hl_row["abs_rel_error"],
        "tolerance": {"rel_tol": tol, "quantity": "mu_macro_vs_mu_p"},
        "repro_cmd": "PYTHONPATH=src python benchmarks/DEM-CLUMP-DIRECT-SHEAR/run.py",
        "spec_correction": case.get("spec_correction"),
        "ladder": rows,
        "bed": {k: bed[k] for k in ("n_particles", "bed_top", "packing_fraction", "steps")},
        "notes": "",
    }
    with open(VERDICT_PATH, "w") as fh:
        json.dump(verdict, fh, indent=2)
    print("\nVERDICT: %s  (headline ratio = %.4f, rel_err = %.2f%%, tol = %.0f%%)"
          % (verdict["verdict"], hl_row["got"],
             100 * hl_row["abs_rel_error"] if hl_row["abs_rel_error"] == hl_row["abs_rel_error"] else float("nan"),
             100 * tol))
    print("verdict ->", VERDICT_PATH)
    return 0 if verdict["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
