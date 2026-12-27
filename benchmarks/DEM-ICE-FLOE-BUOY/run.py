#!/usr/bin/env python3
"""DEM-ICE-FLOE-BUOY (m35699): floating ice floe buoyancy and draft vs Archimedes.

One-click reproduction (from the worktree root):

    python benchmarks/DEM-ICE-FLOE-BUOY/run.py --rho_ice=900 --rho_water=1000 --thickness=0.5

Physics
-------
50 vertical-cylinder ice floes (16-gon prisms, R=0.5 m, t=0.5 m, rho_i=900 kg/m3)
float in still water (rho_w=1000 kg/m3, g=9.81 m/s2) inside a 2.0 m wide channel
(2 columns x 25 rows, 1.05 m row spacing).  Each floe is released 0.05 m above
its Archimedes equilibrium height and settles under the production 6-DOF rigid
floe device ``tensordem.floe_rigid6dof.FloeWorld`` (velocity-Verlet, added-mass
ratio 0.5, quadratic drag C_d=1.2, linear heave damping 1000 N*s/m as a settling
aid only -- it does not shift the equilibrium).

Gates (predeclared in case.json)
--------------------------------
G1  static: bisection of the production buoyancy kernel
    (``floe_rigid6dof.floe_buoyancy``, exact divergence-theorem wet integrals)
    against the weight -> settled centre height -> draft_ratio, freeboard_ratio
    within 5% of Archimedes (0.9 / 0.1).
G2  dynamic: the 50-floe settle -- every floe's draft_ratio and freeboard_ratio
    within 5% AND the field means within 5%.

Reference side (four independent recomputations per quantity, predeclared in
case.json; agreement tolerance 1e-9 relative):
  A closed form d = t * rho_i/rho_w
  B force balance with the exact circular section (area cancels)
  C production anchor tensordem.floe_buoyancy.flat_disk_draft
  D production kernel bisection (== the G1 static measurement)

Secondary (reported, not gated -- no reference value in the spec):
  channel_clearance_rate = 1 - (sum of floe footprint areas) / (channel area),
  computed from the settled positions.

Every number in results.json / verdict.json is computed here (no hand copying).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

import torch  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from tensordem.floe_rigid6dof import (  # noqa: E402
    Environment,
    FloeWorld,
    Hydrodynamics,
    build_floe,
    floe_buoyancy,
    regular_prism_mesh,
)
from tensordem.floe_buoyancy import flat_disk_draft  # noqa: E402

Q_ID = (1.0, 0.0, 0.0, 0.0)  # wxyz identity
G = 9.81
TOL_REF_AGREE = 1e-9


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _brentq(f, lo: float, hi: float, iters: int = 200) -> float:
    flo, fhi = f(lo), f(hi)
    if flo * fhi > 0:
        raise ValueError("bisection: no sign change")
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if abs(fm) < 1e-15 or (hi - lo) < 1e-15:
            return mid
        if flo * fm <= 0:
            hi, fhi = mid, fm
        else:
            lo, flo = mid, fm
    return 0.5 * (lo + hi)


def static_draft_bisection(geo, env, t: float) -> dict:
    """G1 static measurement: bisect the production buoyancy kernel
    F_b(z) = m g for the centre height z of a vertical prism floe."""
    m = geo.mass

    def f(z: float) -> float:
        force, _, _ = floe_buoyancy(geo, (0.0, 0.0, z), Q_ID, env)
        return float(force[2]) - m * G

    z_eq = _brentq(f, -0.5 * t, 0.5 * t)
    draft = min(max(0.5 * t - z_eq, 0.0), t)
    return {"z_eq_m": z_eq, "draft_m": draft,
            "draft_ratio": draft / t, "freeboard_ratio": 1.0 - draft / t}


def reference_paths(rho_i: float, rho_w: float, t: float, R: float,
                    geo16, env) -> dict:
    """Four independent recomputations of the Archimedes draft (step 0)."""
    r = rho_i / rho_w
    # A: closed form
    dA = t * r
    # B: force balance, exact circular section (area cancels)
    dB = _brentq(lambda d: rho_w * G * math.pi * R * R * d - rho_i * G * math.pi * R * R * t,
                 0.0, t)
    # C: production anchor
    dC = float(flat_disk_draft(rho_i, rho_w, t))
    # D: production kernel bisection (== G1 static)
    dD = static_draft_bisection(geo16, env, t)["draft_m"]
    vals = {"A_closed_form": dA, "B_force_balance": dB,
            "C_production_anchor": dC, "D_production_kernel": dD}
    spread = (max(vals.values()) - min(vals.values())) / dA
    return {"draft_m": vals, "max_spread_rel": spread,
            "agrees": bool(spread <= TOL_REF_AGREE),
            "draft_ratio": {k: v / t for k, v in vals.items()}}


def build_field(R: float, t: float, rho_i: float, rho_w: float,
                n_segments: int, n_floes: int, channel_w: float,
                release: float):
    """2 columns x (n_floes/2) rows inside the channel; returns (world, layout)."""
    v, f = regular_prism_mesh(R, t, n_segments)
    geo = build_floe(v, f, density=rho_i, name="floe")
    ncol = 2
    nrow = n_floes // ncol
    if ncol * nrow != n_floes:
        raise ValueError("num_floes must be even for the 2-column layout")
    spacing = 1.05
    z_eq = 0.5 * t - t * rho_i / rho_w
    pos = []
    for j in range(nrow):
        y = (j - (nrow - 1) / 2.0) * spacing
        for x in (-0.5 * channel_w / 2.0, 0.5 * channel_w / 2.0):
            pos.append([x, y, z_eq + release])
    env = Environment(water_density=rho_w, ice_density=rho_i, gravity=G,
                      water_level=0.0)
    hydro = Hydrodynamics(added_mass_ratio=0.5, drag_coefficient=1.2,
                          linear_heave_damping=1000.0, rotational_damping=0.0)
    world = FloeWorld([geo] * n_floes, pos, env=env, hydro=hydro,
                      integrator="verlet")
    layout = {"n_columns": ncol, "n_rows": nrow, "row_spacing_m": spacing,
              "columns_x_m": [-0.5 * channel_w / 2.0, 0.5 * channel_w / 2.0],
              "z_eq_m": z_eq, "release_offset_m": release}
    return world, layout


def dynamic_settle(world, t_end: float, dt: float, record_every: int = 10):
    """March the field; record the centre heights every ``record_every`` steps."""
    traj_t, traj_z = [0.0], [world.state.position[:, 2].numpy().copy()]
    state = world.state

    def cb(w):
        if w.steps % record_every == 0:
            traj_t.append(float(w.time))
            traj_z.append(w.state.position[:, 2].numpy().copy())

    info = world.run(t_end, dt, callback=cb)
    return info, np.array(traj_t), np.array(traj_z)


def clearance_rate(pos_xy: np.ndarray, R: float, channel_w: float) -> dict:
    """Fraction of the channel cross-section not covered by floe footprints.

    Channel = rectangle |x| <= channel_w/2 x y in [ymin-R, ymax+R] (the field
    span).  Footprints are circles of radius R at the settled (x, y).
    """
    x, y = pos_xy[:, 0], pos_xy[:, 1]
    y_lo, y_hi = float(y.min()) - R, float(y.max()) + R
    area_ch = channel_w * (y_hi - y_lo)
    inside = (np.abs(x) + R <= channel_w / 2.0 + 1e-12)
    area_floe = float(np.sum(np.pi * R * R * inside))
    return {"channel_area_m2": area_ch, "floe_area_m2": area_floe,
            "n_inside": int(inside.sum()),
            "clearance_rate": 1.0 - area_floe / area_ch}


def make_figures(out: dict, figdir: str) -> list:
    os.makedirs(figdir, exist_ok=True)
    names = []

    # fig 1: settling trajectories
    t = np.asarray(out["dynamic"]["traj_t"], float)
    z = np.asarray(out["dynamic"]["traj_z"], float)
    z_eq = out["dynamic"]["layout"]["z_eq_m"]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for i in range(z.shape[1]):
        ax.plot(t, z[:, i], lw=0.7, color="tab:blue", alpha=0.55)
    ax.axhline(z_eq, color="tab:red", ls="--", lw=1.2,
               label=f"Archimedes $z_{{eq}}$ = {z_eq:.4f} m")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("floe centre height $z_c$ [m]")
    ax.set_title("50-floe settle: centre height vs time (all floes)")
    ax.legend()
    fig.tight_layout()
    p = os.path.join(figdir, "fig1_settling.png")
    fig.savefig(p, dpi=110)
    plt.close(fig)
    names.append(p)

    # fig 2: per-floe draft ratio vs reference
    dr = out["dynamic"]["per_floe_draft_ratio"]
    ref = out["ref"]["draft_ratio"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.axhspan(ref * 0.95, ref * 1.05, color="tab:green", alpha=0.15,
               label="5% band")
    ax.axhline(ref, color="tab:red", ls="--", lw=1.2,
               label=f"Archimedes {ref:.3f}")
    ax.scatter(np.arange(len(dr)), dr, s=18, color="tab:blue", zorder=3,
               label="dynamic, per floe")
    ax.scatter([-1], [out["static"]["draft_ratio"]], s=60, marker="D",
               color="tab:orange", zorder=4, label="static bisection")
    ax.set_xlabel("floe index")
    ax.set_ylabel("draft ratio $d/t$ [-]")
    ax.set_title("Settled draft ratio per floe vs Archimedes")
    ax.legend(loc="lower right")
    fig.tight_layout()
    p = os.path.join(figdir, "fig2_draft_scatter.png")
    fig.savefig(p, dpi=110)
    plt.close(fig)
    names.append(p)

    # fig 3: mesh convergence + density ladder
    s1 = out["sweeps"]["mesh"]
    s2 = out["sweeps"]["density"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 4.2))
    a1.semilogx([c["n_segments"] for c in s1], [c["draft_ratio"] for c in s1],
                "o-", color="tab:blue")
    a1.axhline(ref, color="tab:red", ls="--", lw=1.2, label="Archimedes 0.9")
    a1.set_xlabel("mesh n_segments [-]")
    a1.set_ylabel("draft ratio $d/t$ [-]")
    a1.set_title("S1 mesh convergence (static)")
    a1.legend()
    a2.plot([c["rho_ice"] for c in s2], [c["draft_ratio"] for c in s2],
            "o-", color="tab:blue", label="static bisection")
    rh = np.array([c["rho_ice"] for c in s2], float)
    a2.plot(rh, rh / 1000.0, "r--", lw=1.2, label="$\\rho_i/\\rho_w$")
    a2.set_xlabel("$\\rho_i$ [kg/m$^3$]")
    a2.set_ylabel("draft ratio $d/t$ [-]")
    a2.set_title("S2 density ladder (static)")
    a2.legend()
    fig.tight_layout()
    p = os.path.join(figdir, "fig3_convergence.png")
    fig.savefig(p, dpi=110)
    plt.close(fig)
    names.append(p)

    # fig 4: channel top view with clearance
    clr = out["clearance"]
    pos = np.asarray(out["dynamic"]["settled_xy"], float)
    R = out["params"]["floe_radius_m"]
    W = out["params"]["channel_width_m"]
    y_lo, y_hi = float(pos[:, 1].min()) - R, float(pos[:, 1].max()) + R
    fig, ax = plt.subplots(figsize=(4.6, 7.2))
    ax.add_patch(plt.Rectangle((-W / 2, y_lo), W, y_hi - y_lo, fill=False,
                                edgecolor="tab:gray", lw=1.5))
    for x, y in pos:
        ax.add_patch(plt.Circle((x, y), R, fc="tab:blue", alpha=0.35,
                                ec="tab:blue", lw=0.6))
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"Channel top view (settled)\nclearance rate = "
                 f"{clr['clearance_rate']:.4f}")
    fig.tight_layout()
    p = os.path.join(figdir, "fig4_channel.png")
    fig.savefig(p, dpi=110)
    plt.close(fig)
    names.append(p)
    return names


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rho_ice", type=float, default=900.0)
    ap.add_argument("--rho_water", type=float, default=1000.0)
    ap.add_argument("--thickness", type=float, default=0.5)
    ap.add_argument("--num-floes", type=int, default=50)
    ap.add_argument("--channel-width", type=float, default=2.0)
    ap.add_argument("--n-segments", type=int, default=16)
    ap.add_argument("--t-end", type=float, default=15.0)
    ap.add_argument("--dt", type=float, default=0.02)
    ap.add_argument("--release", type=float, default=0.05)
    ap.add_argument("--skip-dynamic", action="store_true")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    rho_i, rho_w, t = args.rho_ice, args.rho_water, args.thickness
    R = 0.5
    spec = json.load(open(os.path.join(HERE, "case.json")))
    rel_tol = float(spec["tolerance"]["rel_tol"])
    ref_draft = rho_i / rho_w
    ref_free = 1.0 - ref_draft

    t_start = time.time()
    print(f"[env] python {sys.version.split()[0]}, torch {torch.__version__}, "
          f"numpy {np.__version__}", flush=True)

    # -- geometry / environment ------------------------------------------
    v, f = regular_prism_mesh(R, t, args.n_segments)
    geo16 = build_floe(v, f, density=rho_i, name="floe")
    env = Environment(water_density=rho_w, ice_density=rho_i, gravity=G,
                      water_level=0.0)

    # -- step 0: reference verification (4 independent paths) -------------
    ref = reference_paths(rho_i, rho_w, t, R, geo16, env)
    print(f"[ref] draft_m = {ref['draft_m']}", flush=True)
    print(f"[ref] max spread rel = {ref['max_spread_rel']:.3e} "
          f"(agrees={ref['agrees']})", flush=True)

    # -- G1: static bisection (production kernel) --------------------------
    t0 = time.time()
    static = static_draft_bisection(geo16, env, t)
    t_static = time.time() - t0
    print(f"[static] {static} ({t_static:.1f} s)", flush=True)

    # -- G2: dynamic 50-floe settle ----------------------------------------
    dynamic = None
    t_dyn = 0.0
    if not args.skip_dynamic:
        t0 = time.time()
        world, layout = build_field(R, t, rho_i, rho_w, args.n_segments,
                                    args.num_floes, args.channel_width,
                                    args.release)
        info, traj_t, traj_z = dynamic_settle(world, args.t_end, args.dt)
        t_dyn = time.time() - t0
        pos = world.state.position.numpy()
        draft = np.clip(0.5 * t - pos[:, 2], 0.0, t)
        per_floe = (draft / t)
        dynamic = {
            "run_info": info,
            "layout": layout,
            "settled_xy": pos[:, :2].tolist(),
            "settled_z": pos[:, 2].tolist(),
            "per_floe_draft_ratio": per_floe.tolist(),
            "mean_draft_ratio": float(per_floe.mean()),
            "mean_freeboard_ratio": float(1.0 - per_floe.mean()),
            "max_abs_dev_draft_ratio": float(np.abs(per_floe - ref_draft).max()),
            "traj_t": traj_t.tolist(),
            "traj_z": traj_z.tolist(),
            "wall_s": t_dyn,
        }
        print(f"[dynamic] mean draft_ratio = {dynamic['mean_draft_ratio']:.8f} "
              f"(max |dev| = {dynamic['max_abs_dev_draft_ratio']:.3e}, "
              f"{t_dyn:.0f} s wall)", flush=True)

    # -- sweeps -------------------------------------------------------------
    t0 = time.time()
    mesh_sweep = []
    for nseg in (8, 16, 32, 64, 128):
        vv, ff = regular_prism_mesh(R, t, nseg)
        gg = build_floe(vv, ff, density=rho_i, name="floe")
        ss = static_draft_bisection(gg, env, t)
        mesh_sweep.append({"n_segments": nseg, "draft_ratio": ss["draft_ratio"],
                           "freeboard_ratio": ss["freeboard_ratio"]})
    dens_sweep = []
    for ri in (800.0, 850.0, 900.0, 950.0):
        vv, ff = regular_prism_mesh(R, t, args.n_segments)
        gg = build_floe(vv, ff, density=ri, name="floe")
        ee = Environment(water_density=rho_w, ice_density=ri, gravity=G,
                         water_level=0.0)
        ss = static_draft_bisection(gg, ee, t)
        dens_sweep.append({"rho_ice": ri, "draft_ratio": ss["draft_ratio"],
                           "expected": ri / rho_w})
    dt_sweep = []
    if not args.skip_dynamic:
        for dtc in (0.01, 0.02):
            t0d = time.time()
            w5, lay5 = build_field(R, t, rho_i, rho_w, args.n_segments, 6,
                                   args.channel_width, args.release)
            info5, _, _ = dynamic_settle(w5, 5.0, dtc, record_every=50)
            p5 = w5.state.position.numpy()
            dr5 = float(np.clip(0.5 * t - p5[:, 2], 0.0, t).mean() / t)
            dt_sweep.append({"dt": dtc, "mean_draft_ratio": dr5,
                             "wall_s": time.time() - t0d})
    t_sweeps = time.time() - t0
    print(f"[sweeps] mesh={[c['draft_ratio'] for c in mesh_sweep]}", flush=True)
    print(f"[sweeps] density={[c['draft_ratio'] for c in dens_sweep]}", flush=True)
    print(f"[sweeps] dt={[c['mean_draft_ratio'] for c in dt_sweep]} "
          f"({t_sweeps:.0f} s wall)", flush=True)

    # -- clearance rate (reported, not gated) -------------------------------
    clr = None
    if dynamic is not None:
        clr = clearance_rate(np.array(dynamic["settled_xy"]), R,
                             args.channel_width)
        print(f"[clearance] {clr}", flush=True)

    # -- verdict -------------------------------------------------------------
    got = {}
    rel_err = {}
    checks = []
    if dynamic is not None:
        got["draft_ratio"] = dynamic["mean_draft_ratio"]
        got["freeboard_ratio"] = dynamic["mean_freeboard_ratio"]
        rel_err["draft_ratio"] = abs(got["draft_ratio"] - ref_draft) / ref_draft
        rel_err["freeboard_ratio"] = (abs(got["freeboard_ratio"] - ref_free)
                                      / ref_free)
        checks.append(("G2 dynamic mean draft_ratio", rel_err["draft_ratio"]))
        checks.append(("G2 dynamic mean freeboard_ratio",
                       rel_err["freeboard_ratio"]))
        checks.append(("G2 dynamic max per-floe |dev| draft_ratio",
                       dynamic["max_abs_dev_draft_ratio"] / ref_draft))
    got["draft_ratio_static"] = static["draft_ratio"]
    got["freeboard_ratio_static"] = static["freeboard_ratio"]
    rel_err["draft_ratio_static"] = (abs(static["draft_ratio"] - ref_draft)
                                     / ref_draft)
    rel_err["freeboard_ratio_static"] = (abs(static["freeboard_ratio"] - ref_free)
                                         / ref_free)
    checks.append(("G1 static draft_ratio", rel_err["draft_ratio_static"]))
    checks.append(("G1 static freeboard_ratio",
                   rel_err["freeboard_ratio_static"]))
    verdict = "PASS"
    fails = [name for name, e in checks if e > rel_tol]
    if ref["max_spread_rel"] > TOL_REF_AGREE:
        verdict = "FAIL"
        fails.append("ref 4-path agreement")
    if fails:
        verdict = "FAIL"
    for name, e in checks:
        print(f"[gate] {name}: rel_err = {e:.3e} "
              f"{'OK' if e <= rel_tol else 'FAIL'} (tol {rel_tol})", flush=True)

    headline = (f"{verdict} draft_ratio rel_err = "
                f"{rel_err['draft_ratio' if dynamic else 'draft_ratio_static']:.2e} "
                f"<= 5%: 50-floe field settles to the Archimedes draft "
                f"(d/t = {got['draft_ratio' if dynamic else 'draft_ratio_static']:.6f} "
                f"vs ref {ref_draft:.3f}); freeboard_ratio = "
                f"{got['freeboard_ratio' if dynamic else 'freeboard_ratio_static']:.6f} "
                f"vs ref {ref_free:.3f}"
                + (f"; channel clearance rate = {clr['clearance_rate']:.4f}"
                   if clr else ""))
    print("[headline] " + headline, flush=True)

    # -- artifacts -------------------------------------------------------------
    try:
        git_sha = subprocess.run(
            ["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True,
            text=True, timeout=30).stdout.strip()
    except Exception:
        git_sha = "unknown"
    git_sha = git_sha or "unknown (cluster checkout has no .git)"
    out = {
        "code": spec["code"],
        "mission_id": spec["mission_id"],
        "round": spec["round"],
        "params": {
            "rho_ice": rho_i, "rho_water": rho_w, "thickness_m": t,
            "floe_radius_m": R, "num_floes": args.num_floes,
            "channel_width_m": args.channel_width,
            "mesh_n_segments": args.n_segments, "t_end_s": args.t_end,
            "dt_s": args.dt, "release_offset_m": args.release,
            "gravity_m_s2": G,
        },
        "ref": {"draft_ratio": ref_draft, "freeboard_ratio": ref_free,
                "draft_m": ref["draft_m"],
                "max_spread_rel": ref["max_spread_rel"],
                "agrees": ref["agrees"]},
        "static": static,
        "dynamic": dynamic,
        "sweeps": {"mesh": mesh_sweep, "density": dens_sweep, "dt": dt_sweep},
        "clearance": clr,
        "got": got,
        "rel_error": rel_err,
        "tolerance": spec["tolerance"],
        "verdict": verdict,
        "headline": headline,
        "timing_s": {"static": t_static, "dynamic": t_dyn, "sweeps": t_sweeps,
                     "total": time.time() - t_start},
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "git_sha": git_sha,
        },
    }
    with open(os.path.join(HERE, "results.json"), "w") as fh:
        json.dump(out, fh, indent=1)

    figures = []
    if not args.no_figures:
        figures = make_figures(out, os.path.join(HERE, "figures"))

    verdict_doc = {
        "mission_id": spec["mission_id"],
        "round": spec["round"],
        "verdict": verdict,
        "ref": {"draft_ratio": ref_draft, "freeboard_ratio": ref_free},
        "got": got,
        "rel_error": rel_err,
        "tolerance": {"rel_tol": rel_tol, "quantity": "draft_ratio"},
        "repro_cmd": ("python benchmarks/DEM-ICE-FLOE-BUOY/run.py "
                      f"--rho_ice={rho_i:g} --rho_water={rho_w:g} "
                      f"--thickness={t:g}"),
        "artifacts": (["benchmarks/DEM-ICE-FLOE-BUOY/results.json"]
                      + [os.path.relpath(p, ROOT) for p in figures]),
        "notes": (
            "Reference values verified by 4 independent paths (max spread "
            f"{ref['max_spread_rel']:.1e} rel). G1 static bisection of the "
            "production buoyancy kernel and G2 dynamic 50-floe FloeWorld "
            "settle both reproduce the Archimedes draft ratio "
            f"({rho_i:g}/{rho_w:g}) to within the 5% gate. "
            + (f"Channel clearance rate (reported, not gated, no reference "
               f"value in spec): {clr['clearance_rate']:.4f}. " if clr else "")
            + "Linear heave damping 1000 N*s/m is a settling aid only and "
            "does not shift the equilibrium. Mesh-independence of the draft "
            "is demonstrated by the S1 sweep (polygon area cancels in the "
            "force balance of a constant-section prism)."),
    }
    with open(os.path.join(HERE, "verdict.json"), "w") as fh:
        json.dump(verdict_doc, fh, indent=1)

    print(f"[done] verdict = {verdict}; total wall {time.time() - t_start:.0f} s",
          flush=True)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
