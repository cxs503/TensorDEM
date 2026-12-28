#!/usr/bin/env python
"""DEM-CLUMP-DIRECT-SHEAR -- direct-shear calibration with 2-sphere dumbbell clumps.

Device
------
A direct-shear (plane-Couette) box: rough floor + frictionless side walls + a
rough load-controlled top platen that is dragged in +x.  The bed is filled with
rigid 2-sphere dumbbell clumps (R=5 mm, 2 mm surface gap, rho=2500 kg/m3) in
random orientations.  The platen slides over the full box for the whole shear
stroke (its x-extent covers ``box_x + 2 * max_shear_displacement``), so the bed
stays covered at every strain.  The macroscopic friction
``mu_macro = tau / sigma_n`` is read from the steady part of the shear window
and compared to the target particle friction ``mu_p``.

Headline quantity
-----------------
``ratio = mu_macro / mu_p`` vs the calibration identity ``ref = 1.0``
(Yoon 2007), ``rel_tol = 10 %``.

R2 (m35618) fixes the two defects diagnosed in R1 (m35562):
  * platen slide-off / tunneling -- the R1 platen was a 74 mm box centred on
    the box, so beyond shear strain ~0.9 it no longer covered the bed and the
    servo drove it through the particles and the floor.  It is now a long
    platen spanning the full stroke (see :func:`build_obstacles`).
  * loose ordered bed -- the R1 bed was a 3-column x-aligned lattice with a
    14 mm empty strip (packing fraction 0.376).  The bed is now deposited by
    gravity from a dilute random column (random orientations, no lattice
    order), settled to rest, giving a disordered bed at ~0.40 packing fraction
    and a ~72 mm bed top comparable to the 390-sphere reference bed (73.4 mm).

Engine
------
Reuses ``tensordem.particle.clump_dem.ClumpDEM`` (rigid multi-sphere DEM,
KD-tree narrow phase, Cundall-Strack friction, rolling resistance) with
``BoxObstacle`` walls.  The load servo and the traction read-out are built on
the engine's per-step contact output (``last_contacts`` carries ``fn`` and the
tangential force ``ft``).

Spec correction (documented in case.json)
-----------------------------------------
The machine-ingested spec lists ``n_particles = 390`` (copied from the 390-
sphere reference bed).  390 elongated dumbbells would need a packing fraction
of 0.997 -- physically impossible.  The bed uses 140 clumps (the number of
random-orientation dumbbells that settle into a ~72 mm bed, matching the
sphere reference bed height).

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

from TensorDEM.tensor_dem.particle.clump import (  # noqa: E402
    ClumpParticle,
    SphereMember,
    quat_to_matrix,
)
from TensorDEM.tensor_dem.particle.clump_dem import ClumpDEM  # noqa: E402
from TensorDEM.tensor_dem.contact.clump_contact import BoxObstacle, ContactParams  # noqa: E402

CASE_PATH = os.path.join(BENCHMARK_DIR, "case.json")
ARTIFACTS_DIR = os.path.join(BENCHMARK_DIR, "artifacts")
VERDICT_PATH = os.path.join(BENCHMARK_DIR, "verdict.json")

MISSION_ID = "m35618"
ROUND = 2

# clump geometry (SI)
R = 0.005            # member sphere radius [m]
GAP = 0.002          # surface-to-surface gap [m]
RHO = 2500.0         # density [kg/m^3]
OFF = R + GAP / 2.0  # member centre offset from clump COM [m] (= 6 mm)
PLATEN_HALF_Z = 0.005  # platen half thickness [m]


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


def _member_extent(quat):
    """World vertical/horizontal half-extent of a dumbbell along each axis."""
    rot = quat_to_matrix(quat)
    return np.abs(OFF * rot[:, :, 0])  # (n, 3) = |OFF * body-x in world|


def place_clumps(box, seed, n_particles, column_height=0.18, margin=4e-4):
    """Random sequential placement of non-overlapping dumbbells in a tall column.

    The clumps are spread over the full box footprint and over ``z in
    [0, column_height]`` (above the final bed, inside extended prep walls), then
    dropped by gravity.  Random orientations remove the lattice order of R1.
    """
    box = np.asarray(box, dtype=float)
    rng = np.random.default_rng(seed)
    lo = R + margin
    hi = np.array([box[0] - lo, box[1] - lo, column_height - lo])
    placed = []
    all_mem = []
    tries = 0
    max_tries = 2000000
    sep = 2.0 * R + margin
    while len(placed) < n_particles and tries < max_tries:
        tries += 1
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        w, x, y, z = q
        rot = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ])
        ax = rot[:, 0]
        off = np.abs(OFF * ax)
        c_lo = lo + off
        c_hi = hi - off
        if np.any(c_lo >= c_hi):
            continue
        c = rng.uniform(c_lo, c_hi)
        mm = np.array([c - OFF * ax, c + OFF * ax])
        if all_mem:
            A = np.concatenate(all_mem)
            if np.linalg.norm(A[None, :, :] - mm[:, None, :], axis=2).min() < sep:
                continue
        placed.append((c, q))
        all_mem.append(mm)
    if len(placed) < n_particles:
        raise RuntimeError("could only place %d/%d clumps" % (len(placed), n_particles))
    pos = np.array([p[0] for p in placed])
    quat = np.array([p[1] for p in placed])
    return pos, quat


def _walls(box, wall_height, floor_mu, wall_extra=0.01):
    """Floor + 4 frictionless side walls up to ``wall_height``."""
    bx, by, _ = (float(v) for v in box)
    cx, cy = bx / 2.0, by / 2.0
    t = 0.002
    hh = wall_height / 2.0
    floor = BoxObstacle(center=(cx, cy, -t),
                        half=(bx / 2 + wall_extra, by / 2 + wall_extra, t),
                        mu=floor_mu, name="floor")
    x_lo = BoxObstacle(center=(-t, cy, hh),
                       half=(t, by / 2 + wall_extra, hh + 0.01), mu=0.0, name="x_lo")
    x_hi = BoxObstacle(center=(bx + t, cy, hh),
                       half=(t, by / 2 + wall_extra, hh + 0.01), mu=0.0, name="x_hi")
    y_lo = BoxObstacle(center=(cx, -t, hh),
                       half=(bx / 2 + wall_extra, t, hh + 0.01), mu=0.0, name="y_lo")
    y_hi = BoxObstacle(center=(cx, by + t, hh),
                       half=(bx / 2 + wall_extra, t, hh + 0.01), mu=0.0, name="y_hi")
    return [floor, x_lo, x_hi, y_lo, y_hi]


def platen_half_x(box, max_displacement, margin=0.02):
    """Half x-extent so a platen centred at ``box_x/2`` covers the box for
    every platen displacement in ``[0, max_displacement]``.

    At displacement ``d`` the platen spans ``[box_x/2 - h + d, box_x/2 + h + d]``;
    covering ``[0, box_x]`` at ``d=0`` and ``d=max_displacement`` requires
    ``h >= box_x/2 + max_displacement``.
    """
    return float(box[0]) / 2.0 + float(max_displacement) + margin


def build_obstacles(box, bed_top, mu_p, platen_z=None, max_displacement=0.0,
                    platen_clearance=0.001):
    """Floor (rough), 4 side walls (frictionless), top platen (rough, long).

    Returns ``(obstacles, platen, platen_idx)``.  The platen is a thin box whose
    x-half-size covers the whole box for the full shear stroke; its bottom face
    is placed ``platen_clearance`` above ``bed_top`` unless ``platen_z`` (platen
    centre z) is given.
    """
    bx, by, bz = (float(v) for v in box)
    cx, cy = bx / 2.0, by / 2.0
    walls = _walls(box, bz, mu_p)
    hx = platen_half_x(box, max_displacement)
    hy = by / 2.0 - 0.002  # 2 mm inside the frictionless y walls
    zc = (bed_top + platen_clearance + PLATEN_HALF_Z) if platen_z is None else float(platen_z)
    platen = BoxObstacle(center=(cx, cy, zc), half=(hx, hy, PLATEN_HALF_Z),
                         mu=mu_p, name="platen")
    obstacles = walls + [platen]
    return obstacles, platen, len(obstacles) - 1


def _snapshot(sim):
    return {
        "pos": sim.pos.copy(),
        "quat": sim.quat.copy(),
        "vel": sim.vel.copy(),
        "omega": sim.omega.copy(),
    }


def _zeta_from_restitution(e):
    e = max(min(float(e), 1.0 - 1e-12), 1e-6)
    ln_e = math.log(e)
    return abs(ln_e) / math.sqrt(math.pi ** 2 + ln_e ** 2)


def _member_bed_top(sim):
    """Bed surface height: highest member-sphere top (max member z + R)."""
    mc = sim.member_centers()
    return float(mc[:, 2].max() + R)


def prepare_bed(particle, box, p, seed):
    """Random rain deposition -> gravity fall -> strongly damped settle.

    Mirrors the sphere direct-shear bed prep (no pre-consolidation): a dilute
    random column of clumps falls into the box and is settled to rest, leaving a
    disordered bed.  The prep walls extend above the box so the falling clumps
    cannot spill; the shear device then uses walls at the box height.
    """
    dt = p["dt"]
    box = np.asarray(box, dtype=float)
    col_h = float(p.get("prep_column_height", 0.18))
    wall_h = float(p.get("prep_wall_height", 0.25))
    pos, quats = place_clumps(box, seed, int(p["n_particles"]), column_height=col_h)
    n = len(pos)
    params = ContactParams(kn=p["kn"], kt_ratio=p["kt_ratio"],
                           zeta=_zeta_from_restitution(p["restitution"]),
                           mu=p["mu_p_target"], mu_roll=p["mu_rolling"])
    obstacles = _walls(box, wall_h, p["mu_p_target"])
    parts = [particle.__class__(members=particle.members, density=particle.density)
             for _ in range(n)]
    sim = ClumpDEM(parts, pos, quats, obstacles=obstacles, params=params, dt=dt)

    # phase 1: free fall into the box (fixed deterministic steps)
    n_fall = max(int(round(p["settle_collapse_time"] / dt)), 100)
    for _ in range(n_fall):
        sim.step()
    # phase 2: strongly damped settle to rest (fixed deterministic steps)
    n_settle = max(int(round(p["settle_damping_time"] / dt)), 100)
    damp = math.exp(-dt / p["settle_damping_tau"])
    for _ in range(n_settle):
        sim.step()
        sim.vel *= damp
        sim.omega *= damp

    bed_top = _member_bed_top(sim)
    area = float(box[0] * box[1])
    vol = n * particle.volume
    snap = _snapshot(sim)
    return {
        "snap": snap,
        "n_particles": n,
        "steps": int(sim.step_count),
        "bed_top": bed_top,
        "packing_fraction": float(vol / (area * max(bed_top, 1e-12))),
        "volume": float(vol),
        "max_speed_end": float(np.linalg.norm(sim.vel, axis=1).max()),
    }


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
    """One (mu_p, sigma_n) point from the shared settled bed.

    Consolidate under the load servo to ``sigma_n``, then shear the long platen
    in +x at ``shear_velocity`` until the strain target (or stationarity).
    """
    box = np.asarray(p["box"], dtype=float)
    dt = p["dt"]
    area = float(box[0] * box[1])
    n_target = sigma_n * area

    n = int(bed["n_particles"])
    params = ContactParams(kn=p["kn"], kt_ratio=p["kt_ratio"],
                           zeta=_zeta_from_restitution(p["restitution"]),
                           mu=mu_p, mu_roll=p["mu_rolling"])
    bed_height = max(bed["bed_top"], 1e-3)
    shear_v = p["shear_velocity"]
    max_disp = p["shear_strain_max"] * bed_height
    obstacles, platen, platen_idx = build_obstacles(
        box, bed["bed_top"], mu_p, max_displacement=max_disp)
    parts = [make_particle() for _ in range(n)]
    sim = ClumpDEM(parts, bed["snap"]["pos"].copy(), bed["snap"]["quat"].copy(),
                   obstacles=obstacles, params=params, dt=dt)
    sim.vel[:] = bed["snap"]["vel"]
    sim.omega[:] = bed["snap"]["omega"]

    bed_mass = n * make_particle().mass
    plate_mass = p["servo_plate_mass_frac"] * bed_mass
    v_limit = p["servo_v_limit"]
    servo_zeta = p["servo_damping_ratio"]
    vz = 0.0
    plate_kind = 1 + platen_idx
    floor_kind = 1  # obstacles[0] is the floor

    def step_once(drive_x):
        nonlocal vz
        c = sim.step()
        pm = c["kind"] == plate_kind
        fn = c["fn"][pm]
        ft = c["ft"][pm]
        n_meas = float(fn.sum()) if len(fn) else 0.0
        fx = float(ft[:, 0].sum()) if len(ft) else 0.0
        # Load-controlled servo: M_p a_z = N_meas - N_target - c_servo v_z.
        # The adaptive damping c_servo = 2 zeta sqrt(M_p K), K = kn * n_contacts,
        # keeps the explicit integration well inside its stability limit.
        nc = max(int(pm.sum()), 4)
        k_est = 0.5 * params.kn * nc
        c_servo = 2.0 * servo_zeta * math.sqrt(plate_mass * k_est)
        a_z = (n_meas - n_target - c_servo * vz) / plate_mass
        vz = float(np.clip(vz + a_z * dt, -v_limit, v_limit))
        platen.velocity = np.array([shear_v if drive_x else 0.0, 0.0, vz])
        # floor traction cross-check (force of floor on the bed, x component)
        fm = c["kind"] == floor_kind
        fx_floor = float(c["ft"][fm][:, 0].sum()) if fm.any() else 0.0
        return fx / area, n_meas / area, fx_floor / area

    # ---- consolidation: servo to sigma_n (platen parked, no shear) --------
    n_consol = max(int(round(p["consol_time"] / dt)), 50)
    for _ in range(n_consol):
        step_once(drive_x=False)
    c = sim.last_contacts
    pm = c["kind"] == plate_kind
    sigma_consol = float(c["fn"][pm].sum()) / area if pm.any() else float("nan")

    # ---- shear: drive +x, servo holds sigma_n -----------------------------
    n_shear = max(int(round(p["shear_strain_target"] * bed_height / shear_v / dt)), 100)
    n_shear_max = max(int(round(p["shear_strain_max"] * bed_height / shear_v / dt)), n_shear)
    sample_every = max(int(p["sample_every"]), 1)
    tau_hist, sig_hist, disp_hist = [], [], []
    tauf_hist, platen_z_hist, bedtop_hist = [], [], []
    shear_stop_reason = "reached shear_strain_target"
    disp = 0.0
    for k in range(n_shear_max):
        tau, sigma, tau_f = step_once(drive_x=True)
        disp += shear_v * dt
        if k % sample_every == 0:
            tau_hist.append(tau)
            sig_hist.append(sigma)
            tauf_hist.append(tau_f)
            disp_hist.append(disp / bed_height)
            platen_z_hist.append(float(platen.center[2]))
            bedtop_hist.append(_member_bed_top(sim))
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
    # z-profile of the final x-velocity (linear Couette check)
    vx_prof = []
    z_edges = np.linspace(0.0, max(bed_height, 1e-9), 9)
    for j in range(len(z_edges) - 1):
        sel = (sim.pos[:, 2] >= z_edges[j]) & (sim.pos[:, 2] < z_edges[j + 1])
        vx_prof.append(float(sim.vel[sel, 0].mean()) if sel.any() else float("nan"))

    tau_s = _steady(tau_hist)
    sig_s = _steady(sig_hist)
    tauf_s = _steady(tauf_hist)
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
    n_layers = bed_height / (2.0 * R)
    g3 = n_layers >= 3.0
    if not g3:
        reasons.append("G3 bulkness: bed %.1f layers < 3" % n_layers)
    # platen must stay on top of the bed (no tunneling / slide-off)
    z_min_platen = min(platen_z_hist) if platen_z_hist else float("nan")
    g4 = bool(z_min_platen - PLATEN_HALF_Z > 0.0)
    if not g4:
        reasons.append("G4 platen above floor: min platen_z = %.4f m" % z_min_platen)
    usable = bool(g1 and g2 and g3 and g4)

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
            "tau_floor_pa": tauf_s["mean"],
            "tau_floor_vs_platen_rel": float(abs(tauf_s["mean"] / tau_s["mean"] + 1.0))
            if tau_s["mean"] else float("nan"),
            "mu_macro": mu_macro,
            "mu_over_mu_p": ratio,
            "drift_rel": drift_rel,
            "g1_validity": bool(g1),
            "g2_stationarity": bool(g2),
            "g3_bulkness": bool(g3),
            "g4_platen_above_floor": bool(g4),
            "usable": usable,
            "reject_reasons": reasons,
        },
        "history": {
            "tau": tau_hist,
            "sigma": sig_hist,
            "tau_floor": tauf_hist,
            "disp": disp_hist,
            "platen_z": platen_z_hist,
            "bed_top": bedtop_hist,
        },
        "vx_profile": vx_prof,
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
    ap = argparse.ArgumentParser(description="DEM-CLUMP-DIRECT-SHEAR benchmark (m35618)")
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
    hl = p["headline_point"]

    t0 = time.time()
    particle = make_particle()
    bed = prepare_bed(particle, p["box"], p, p["seed"])
    t_bed = time.time() - t0
    print("[bed] n=%d top=%.4f m pf=%.3f steps=%d maxv=%.2e (%.1f s)"
          % (bed["n_particles"], bed["bed_top"], bed["packing_fraction"],
             bed["steps"], bed["max_speed_end"], t_bed), flush=True)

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
        print("[%s] mu_macro=%.4f ratio=%.4f sigma=%.0f tau=%.0f usable=%s (%.1f s)"
              % (tag, rec["level"]["mu_macro"], rec["level"]["mu_over_mu_p"],
                 rec["level"]["sigma_pa"], rec["level"]["tau_pa"],
                 rec["level"]["usable"], rec["secs"]), flush=True)

    # headline = the spec's (mu_p_target, sigma_n) point
    hl_rec = next(r for r in recs
                  if r["case"]["mu_p"] == hl["mu_p"]
                  and r["case"]["sigma_target_pa"] == float(hl["sigma_n_pa"]))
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
            "sigma_pa": hl_rec["level"]["sigma_pa"],
            "tau_pa": hl_rec["level"]["tau_pa"],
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
             100 * tol), flush=True)
    print("verdict ->", VERDICT_PATH, flush=True)
    return 0 if verdict["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
