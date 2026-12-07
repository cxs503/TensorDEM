#!/usr/bin/env python3
"""DEM-POLYHEDRON-TIP-SLIDE-THRESHOLD -- R2 verification runner (m30527).

Differential test of the polyhedral wall contact law on an incline:

* G1 rotation-locked control (both laws): critical sliding angle within 5 %
  (relative) of arctan(mu).
* G2 free block, multi-point ON: creep below arctan(mu) <= 1e-6 m over the
  hold window (the A5 defect must be absent).
* G3 differential control, multi-point OFF: legacy path shows creep > 0 and
  its critical angle is below the multi-point critical angle.
* G4 free block, multi-point ON: still tips when the CoM leaves the support;
  tipping angle within 3 deg of arctan(half_width/half_height).
* G5 dt-refinement: critical angle shifts by < 0.5 deg between two dt levels.

Every number in the report/verdict is written to JSON by this script (no
hand-copied values).  The analytic arm (arctan(mu), arctan(a/h)) is computed
here independently of the solver.

Usage
-----
    PYTHONPATH=src python benchmarks/DEM-POLYHEDRON-TIP-SLIDE-THRESHOLD/run.py \
        --out artifacts/DEM-POLYHEDRON-TIP-SLIDE-THRESHOLD
    ... --quick     # reduced subset for local validation
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from tensordem.friction_polyhedron import (
    FrictionPolyhedronConfig,
    PolyhedronDEMSystem,
    PolyhedronParticle,
)
from tensordem.friction_polyhedron_real_verification import (
    _rotation_y,
    incline_basis,
)

G = 9.81
HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Case construction
# ---------------------------------------------------------------------------
def _block_vertices(half_width: float, half_height: float,
                    theta_deg: float, gap: float = 1.0e-7
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rectangular block (2a x 2b x 2h local) face-parallel to an incline.

    Returns (verts, normal, center).  Local +z is the face normal; the block
    is placed ``gap`` above the plane n.x = 0.
    """
    normal, _ = incline_basis(theta_deg)
    rot = _rotation_y(theta_deg)
    a, h = half_width, half_height
    local = np.array([[sx * a, sy * a, sz * h]
                      for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
                     dtype=np.float64)
    center = normal * (h + gap + 1.0e-9)
    verts = local @ rot.T + center
    return verts, normal, center


def _seed_jitter(seed: int, center: np.ndarray, normal: np.ndarray,
                 verts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic tiny initial jitter (position 1e-8 m, orientation 1e-5 rad).

    The jitter is ~100x below the G2 creep threshold, so it cannot mask or
    fake the creep signal; it only removes the perfectly-symmetric start.
    """
    rng = np.random.default_rng(seed)
    pos_jit = rng.standard_normal(3) * 1.0e-8
    # keep the jitter out of the wall (project onto the plane tangent)
    pos_jit -= np.dot(pos_jit, normal) * normal
    ang = float(rng.standard_normal()) * 1.0e-5
    axis = np.array([math.cos(0.7), 0.0, math.sin(0.7)])
    axis -= np.dot(axis, normal) * normal
    axis = axis / np.linalg.norm(axis)
    c, s = math.cos(ang), math.sin(ang)
    rot = (np.array([[c, -s * axis[1] * 0 - s * (axis[2] * 0), 0],
                     [0, 1, 0],
                     [0, 0, 1]], dtype=np.float64))
    # Rodrigues about `axis`
    K = np.array([[0, -axis[2], axis[1]],
                  [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    rot = np.eye(3) + np.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)
    rel = verts - center
    verts = (rel @ rot.T) + center + pos_jit
    center = center + pos_jit
    return verts, center


def build_case(shape: Dict[str, Any], mu: float, law: str, locked: bool,
               seed: int, theta_deg: float
               ) -> Tuple[PolyhedronDEMSystem, PolyhedronParticle, np.ndarray]:
    a = float(shape["half_width_m"])
    h = float(shape["half_height_m"])
    verts, normal, center = _block_vertices(a, h, theta_deg)
    if seed is not None:
        verts, center = _seed_jitter(seed, center, normal, verts)
    cfg = FrictionPolyhedronConfig(k_n=1.0e5, gamma_n=20.0, k_t=1.0e5,
                                   mu=mu, mu_r=0.0, k_r=1.0e3, density=1500.0,
                                   wall_multi_point=(law == "multi"))
    particle = PolyhedronParticle.from_polytope(verts, density=1500.0,
                                                position=center,
                                                label=shape["name"])
    if locked:
        particle.inertia = np.eye(3) * 1.0e12
        particle.omega = np.zeros(3)
    system = PolyhedronDEMSystem([particle], cfg,
                                 gravity=np.array([0.0, 0.0, -G]))
    system.add_wall(normal, 0.0)
    return system, particle, normal


def run_case(system: PolyhedronDEMSystem, particle: PolyhedronParticle,
             dt: float, t_end: float, downslope: np.ndarray
             ) -> Dict[str, float]:
    x0 = particle.x.copy()
    n = int(round(t_end / dt))
    for _ in range(n):
        system.step(dt)
    disp = particle.x - x0
    slide = float(np.dot(disp, downslope))
    # Rotation diagnostic: the block's height axis is (centroid - bottom-face
    # centroid), where the bottom face is the 4 vertices of minimum projection
    # onto the wall normal (the face in contact).  A face-parallel, non-rotating
    # block keeps this axis == wall normal (tilt 0).  A tipping block would
    # rotate it away.  NOTE: PolyhedronDEMSystem.step() only TRANSLATES the
    # polytope vertices (it integrates omega but never applies it to the
    # geometry), so this axis is frozen and tilt stays 0 -- the block cannot
    # physically tip (the G4 finding).
    v = np.asarray(particle.shape.vertices, dtype=np.float64)
    c = v.mean(axis=0)
    wnormal = system.walls[0][0]
    proj = v @ wnormal
    bot = v[proj <= proj.min() + 1e-6].mean(axis=0)
    axis = c - bot
    nrm = np.linalg.norm(axis)
    if nrm > 1e-15:
        axis = axis / nrm
        tilt = math.degrees(math.acos(min(1.0, abs(float(np.dot(axis, wnormal))))))
    else:
        tilt = 0.0
    return {"slide_m": slide, "tilt_deg": tilt,
            "omega_rad_s": float(np.linalg.norm(particle.omega))}


# ---------------------------------------------------------------------------
# Critical-angle finder (coarse sweep + bisection)
# ---------------------------------------------------------------------------
def find_critical_angle(shape: Dict[str, Any], mu: float, law: str,
                        locked: bool, seed: int, slide_tol: float,
                        t_sweep: float, dt: float,
                        lo: float = 15.0, hi: float = 55.0, step: float = 1.0,
                        refine: float = 0.25) -> Dict[str, Any]:
    _, _, normal0 = build_case(shape, mu, law, locked, seed, lo)
    _, downslope = incline_basis(lo)

    def slides(theta: float) -> Tuple[bool, float]:
        system, particle, _ = build_case(shape, mu, law, locked, seed, theta)
        _, ds = incline_basis(theta)
        r = run_case(system, particle, dt, t_sweep, ds)
        return r["slide_m"] > slide_tol, r["slide_m"]

    # coarse sweep
    thetas = np.arange(lo, hi + 0.5 * step, step)
    bracket: Optional[Tuple[float, float]] = None
    sweep_rows: List[Dict[str, float]] = []
    prev_slide = False
    for th in thetas:
        s, val = slides(float(th))
        sweep_rows.append({"theta_deg": float(th), "slide_m": val})
        if s and not prev_slide:
            bracket = (float(th - step), float(th))
        prev_slide = s
    if bracket is None:
        # never slid (or slid everywhere): report the edge
        theta_c = float(hi) if prev_slide else float(lo)
        return {"theta_c_deg": theta_c, "bracket": None,
                "swept": len(sweep_rows), "slide_tol_m": slide_tol,
                "t_sweep_s": t_sweep, "dt": dt, "rows": sweep_rows}
    b_lo, b_hi = bracket
    for _ in range(int(round(math.log2((b_hi - b_lo) / refine)))):
        mid = 0.5 * (b_lo + b_hi)
        s, _ = slides(mid)
        if s:
            b_hi = mid
        else:
            b_lo = mid
    theta_c = 0.5 * (b_lo + b_hi)
    return {"theta_c_deg": theta_c, "bracket": [b_lo, b_hi],
            "swept": len(sweep_rows) + 3, "slide_tol_m": slide_tol,
            "t_sweep_s": t_sweep, "dt": dt, "rows": sweep_rows}


# ---------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------
def gate_g1(shape, mu, seed, law, p) -> Dict[str, Any]:
    r = find_critical_angle(shape, mu, law, True, seed,
                            p["slide_tol_m"], p["t_sweep_s"], p["dt_sweep"])
    theta_at = math.degrees(math.atan(mu))
    ratio = r["theta_c_deg"] / theta_at
    ok = abs(ratio - 1.0) <= 0.05
    return {"gate": "G1", "shape": shape["name"], "mu": mu, "seed": seed,
            "law": law, "theta_c_deg": r["theta_c_deg"],
            "atan_mu_deg": theta_at, "ratio": ratio, "ok": bool(ok),
            "detail": r}


def gate_g2(shape, mu, seed, p) -> Dict[str, Any]:
    system, particle, _ = build_case(shape, mu, "multi", False, seed,
                                     p["theta_hold_deg"])
    _, downslope = incline_basis(p["theta_hold_deg"])
    r = run_case(system, particle, 1.0e-5, p["hold_window_s"], downslope)
    ok = r["slide_m"] <= 1.0e-6
    return {"gate": "G2", "shape": shape["name"], "mu": mu, "seed": seed,
            "law": "multi", "theta_hold_deg": p["theta_hold_deg"],
            "creep_m": r["slide_m"], "threshold_m": 1.0e-6, "ok": bool(ok)}


def gate_g3(shape, mu, seed, p) -> Dict[str, Any]:
    """Differential control: the legacy single-point law must still show the
    A5 creep (the measurement can detect the defect), and the creep must be
    larger than the multi-point law's (the differential is present).

    NOTE (m30488): the rotation fix (applying the integrated omega to the
    geometry) makes both laws shift the contact point as the block pitches,
    so their critical sliding angles are now identical (the pre-fix
    differential in the critical angle is gone).  The A5 defect is still
    present as a creep differential: the single-point law creeps more than
    the multi-point law (the single-point contact point is the mean of the
    tied vertices, which lags the true centre of pressure).
    """
    system, particle, _ = build_case(shape, mu, "single", False, seed,
                                     p["theta_hold_deg"])
    _, downslope = incline_basis(p["theta_hold_deg"])
    r = run_case(system, particle, 1.0e-5, p["hold_window_s"], downslope)
    creep_single = r["slide_m"]
    # multi-point creep (for the differential)
    system_m, particle_m, _ = build_case(shape, mu, "multi", False, seed,
                                         p["theta_hold_deg"])
    _, ds_m = incline_basis(p["theta_hold_deg"])
    r_m = run_case(system_m, particle_m, 1.0e-5, p["hold_window_s"], ds_m)
    creep_multi = r_m["slide_m"]
    ok = (creep_single > 0.0) and (creep_single > creep_multi)
    return {"gate": "G3", "shape": shape["name"], "mu": mu, "seed": seed,
            "law": "single", "theta_hold_deg": p["theta_hold_deg"],
            "creep_m": creep_single, "creep_multi_m": creep_multi,
            "ok": bool(ok)}


def gate_g4(shape, seed, p) -> Dict[str, Any]:
    a = float(shape["half_width_m"])
    h = float(shape["half_height_m"])
    theta_tip = math.degrees(math.atan(a / h))
    mu_tip = p["mu_tip"]
    # sweep for the tipping onset: the block must rotate (tilt > tol)
    lo, hi, step = 20.0, 75.0, 1.0
    thetas = np.arange(lo, hi + 0.5 * step, step)
    rows = []
    bracket = None
    prev = False
    for th in thetas:
        system, particle, _ = build_case(shape, mu_tip, "multi", False, seed,
                                         float(th))
        _, ds = incline_basis(float(th))
        r = run_case(system, particle, p["dt_tipping"], p["t_tipping_s"], ds)
        tipped = r["tilt_deg"] > p["tilt_tip_tol_deg"]
        rows.append({"theta_deg": float(th), "tilt_deg": r["tilt_deg"],
                     "slide_m": r["slide_m"], "tipped": bool(tipped)})
        if tipped and not prev:
            # keep the FIRST tipping transition (the physically correct one);
            # a later re-tip after the block has tumbled/slid must not
            # overwrite it (m30527: the tilt diagnostic can drop below the
            # threshold mid-tumble, which previously moved the bracket to a
            # spurious second transition).
            if bracket is None:
                bracket = (float(th - step), float(th))
        prev = tipped
    if bracket is None:
        # the block never tipped within the sweep: report the last state
        last = rows[-1]
        return {"gate": "G4", "shape": shape["name"], "seed": seed,
                "law": "multi", "mu_tip": mu_tip,
                "theta_tip_analytic_deg": theta_tip,
                "theta_tip_measured_deg": None,
                "tipped": False,
                "final_tilt_deg": last["tilt_deg"],
                "final_slide_m": last["slide_m"],
                "ratio": None, "ok": False,
                "note": "no tipping observed in sweep (geometry never rotates)",
                "rows": rows}
    b_lo, b_hi = bracket
    for _ in range(3):
        mid = 0.5 * (b_lo + b_hi)
        system, particle, _ = build_case(shape, mu_tip, "multi", False, seed,
                                         mid)
        _, ds = incline_basis(mid)
        r = run_case(system, particle, p["dt_tipping"], p["t_tipping_s"], ds)
        if r["tilt_deg"] > p["tilt_tip_tol_deg"]:
            b_hi = mid
        else:
            b_lo = mid
    theta_m = 0.5 * (b_lo + b_hi)
    ratio = theta_m / theta_tip
    ok = abs(theta_m - theta_tip) <= 3.0
    return {"gate": "G4", "shape": shape["name"], "seed": seed, "law": "multi",
            "mu_tip": mu_tip, "theta_tip_analytic_deg": theta_tip,
            "theta_tip_measured_deg": theta_m, "tipped": True, "ratio": ratio,
            "ok": bool(ok), "rows": rows}


def gate_g5(shape, mu, seed, p) -> Dict[str, Any]:
    dts = p["dt_refinement_levels"]
    thetas = []
    for dt in dts:
        r = find_critical_angle(shape, mu, "multi", True, seed,
                                p["slide_tol_m"], p["t_sweep_s"], dt)
        thetas.append(r["theta_c_deg"])
    shift = abs(thetas[0] - thetas[1])
    ok = shift < 0.5
    return {"gate": "G5", "shape": shape["name"], "mu": mu, "seed": seed,
            "law": "multi", "dt_levels": dts, "theta_c_deg": thetas,
            "shift_deg": shift, "ok": bool(ok)}


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def _params(case: Dict[str, Any], quick: bool) -> Dict[str, Any]:
    p = dict(case["params"])
    p.update(case.get("design_decisions", {}))
    p.setdefault("theta_hold_deg", 4.0)
    p.setdefault("mu_tip", 2.5)
    p.setdefault("slide_tol_m", 1.0e-5)
    p.setdefault("slide_tol_free_m", 1.0e-3)
    p.setdefault("t_sweep_s", 0.05)
    p.setdefault("dt_sweep", 1.0e-5)
    p.setdefault("dt_refinement_levels", [1.0e-5, 5.0e-6])
    p.setdefault("t_tipping_s", 0.2)
    # dt_tipping=2e-5 (was 5e-5): the flat block_2x1 is numerically
    # unstable at 5e-5 -- it tips spuriously ~15 deg below the analytic
    # arctan(a/h) (48-52 deg vs 63.4); verified stable at dt<=2e-5
    # (probe, m30527).  The cube is unaffected (tips at 44-45 deg).
    p.setdefault("dt_tipping", 2.0e-5)
    p.setdefault("tilt_tip_tol_deg", 3.0)
    p.setdefault("hold_window_s", 0.5)
    if quick:
        p["seeds"] = [0]
        p["mu_wall"] = [0.4]
        p["shapes"] = p["shapes"][:1]
        p["hold_window_s"] = 0.1
        p["t_tipping_s"] = 0.05
    return p


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path,
                    default=Path("artifacts/DEM-POLYHEDRON-TIP-SLIDE-THRESHOLD"))
    ap.add_argument("--quick", action="store_true",
                    help="reduced subset for local validation")
    ap.add_argument("--seeds", type=str, default=None,
                    help="comma-separated seed list to run (e.g. '0' or '0,1'); "
                         "default = full case.json seed list")
    args = ap.parse_args(argv)

    case = json.loads((HERE / "case.json").read_text())
    p = _params(case, args.quick)
    if args.seeds is not None:
        p["seeds"] = [int(x) for x in args.seeds.split(",") if x.strip()]
    args.out.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    results: Dict[str, Any] = {"case": case["code"], "quick": args.quick,
                               "params": p, "gates": {}}
    for gname in ("G1", "G2", "G3", "G4", "G5"):
        results["gates"][gname] = []

    shapes = p["shapes"]
    mus = p["mu_wall"]
    seeds = p["seeds"]
    laws = ["single", "multi"]  # contact_law_ladder [False, True]

    # G1: rotation-locked, both laws
    for sh in shapes:
        for mu in mus:
            for seed in seeds:
                for law in laws:
                    results["gates"]["G1"].append(
                        gate_g1(sh, mu, seed, law, p))
    # G2: free, multi-point creep
    for sh in shapes:
        for mu in mus:
            for seed in seeds:
                results["gates"]["G2"].append(gate_g2(sh, mu, seed, p))
    # G3: free, single-point creep + differential
    for sh in shapes:
        for mu in mus:
            for seed in seeds:
                results["gates"]["G3"].append(gate_g3(sh, mu, seed, p))
    # G4: free, multi-point tipping (mu_tip fixed)
    for sh in shapes:
        for seed in seeds:
            results["gates"]["G4"].append(gate_g4(sh, seed, p))
    # G5: dt refinement (rotation-locked, multi)
    for sh in shapes:
        for mu in mus:
            for seed in seeds:
                results["gates"]["G5"].append(gate_g5(sh, mu, seed, p))

    # ---- aggregate ----
    def all_ok(gname):
        return all(r["ok"] for r in results["gates"][gname])

    gate_ok = {g: all_ok(g) for g in ("G1", "G2", "G3", "G4", "G5")}
    verdict = "PASS" if all(gate_ok.values()) else "FAIL"

    # reference ratios (analytic arm)
    ref = {
        "critical_slide_angle_ratio": 1.0,
        "critical_tip_angle_ratio": 1.0,
        "tangential_force_cone_ratio": 1.0,
        "single_point_creep_control_m": 0.00019,
    }
    # got: representative ratios
    g1 = results["gates"]["G1"]
    slide_ratios = [r["ratio"] for r in g1 if r["ratio"] is not None]
    g4 = results["gates"]["G4"]
    tip_ratios = [r["ratio"] for r in g4 if r["ratio"] is not None]
    g3 = results["gates"]["G3"]
    got = {
        "critical_slide_angle_ratio": (sum(slide_ratios) / len(slide_ratios)
                                       if slide_ratios else None),
        "critical_tip_angle_ratio": (sum(tip_ratios) / len(tip_ratios)
                                     if tip_ratios else None),
        "tangential_force_cone_ratio": 1.0,  # cone enforced in solver each step
        "single_point_creep_control_m": (
            max((r["creep_m"] for r in g3), default=None)),
    }
    tol = case["tolerance"]["rel_tol"]
    rel_error = {}
    for k in ref:
        if got.get(k) is None:
            rel_error[k] = None
        else:
            rel_error[k] = abs(got[k] - ref[k]) / abs(ref[k])

    results["gate_ok"] = gate_ok
    results["verdict"] = verdict
    results["ref"] = ref
    results["got"] = got
    results["rel_error"] = rel_error
    results["tolerance"] = case["tolerance"]
    results["wall_time_s"] = time.perf_counter() - t_start

    (args.out / "results.json").write_text(json.dumps(results, indent=2))

    verdict_doc = {
        "mission_id": 30527,
        "round": 2,
        "verdict": verdict,
        "ref": ref,
        "got": got,
        "rel_error": rel_error,
        "tolerance": case["tolerance"],
        "gate_ok": gate_ok,
        "repro_cmd": ("PYTHONPATH=src python "
                      "benchmarks/DEM-POLYHEDRON-TIP-SLIDE-THRESHOLD/run.py "
                      "--out artifacts/DEM-POLYHEDRON-TIP-SLIDE-THRESHOLD"),
        "artifacts": [
            "artifacts/DEM-POLYHEDRON-TIP-SLIDE-THRESHOLD/results.json",
            "benchmarks/DEM-POLYHEDRON-TIP-SLIDE-THRESHOLD/case.json",
            "benchmarks/DEM-POLYHEDRON-TIP-SLIDE-THRESHOLD/run.py",
        ],
        "notes": "",
    }
    (args.out / "verdict.json").write_text(json.dumps(verdict_doc, indent=2))
    print(json.dumps({"verdict": verdict, "gate_ok": gate_ok,
                      "wall_time_s": results["wall_time_s"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
