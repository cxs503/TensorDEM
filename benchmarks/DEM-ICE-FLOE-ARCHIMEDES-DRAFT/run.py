#!/usr/bin/env python3
"""DEM-ICE-FLOE-ARCHIMEDES-DRAFT (R1): Archimedes draft & freeboard of a floating ice floe.

One-click reproduction (from the worktree root):

    PYTHONPATH=src python benchmarks/DEM-ICE-FLOE-ARCHIMEDES-DRAFT/run.py

Case: a single flat circular ice floe (vertical cylinder, R=0.5 m, t=1.0 m,
rho_ice=917 kg/m3) released from rest with its centre at the free surface
(spec initial_position = [0,0,0]) in seawater (rho_water=1025 kg/m3,
g=9.81 m/s2).  Hydrostatic equilibrium (Archimedes) requires the settled
draft to be

    d = (rho_ice/rho_water) * t = 0.8946341463414634 m
    freeboard = t - d = 0.10536585365853657 m

and the submerged volume fraction to equal the density ratio 917/1025.

What is verified (production code path, no reimplementation):

* ``tensordem.floe_buoyancy.FlatDiskHeaveFloe`` -- the rigid 1-DOF (heave)
  integrator that drives the *shipped* flat-disk buoyancy force kernel
  ``F_b(y) = rho_w g pi R^2 clamp(t/2 - y, 0, t)`` plus linear wet drag.
  The floe is released from the spec initial condition and integrated with
  RK4 for 10000 steps (spec integration_steps) at dt = 0.002 s (spec dt is
  null; 20 s total ~ 10.5 heave periods).  A linear wet drag
  (zeta ~ 0.3) damps the transient; the equilibrium is drag-independent
  (drag vanishes at rest), so this does not bias the Archimedes check.

* Settled draft / freeboard / submerged fraction are read from the
  integrated trajectory and compared with the analytic references
  (rel_tol = 0.05 per spec).

* Static force balance at the settled state: (F_b - m g)/(m g) ~ 0.

* Cross-check against the repo's analytic anchor
  ``flat_disk_draft`` (dynamics vs closed form).

* Convergence: dt in {0.002, 0.001, 0.0005} s at fixed total time 20 s.

* Sensitivity: release height y0 in {0.0, -0.2, +0.2} m (equilibrium must
  be independent of the initial condition).

The spec's suggested_command (``python -m tensordem.floe_buoyancy ...``)
does not exist -- the module ships no CLI; this run.py follows the repo's
established benchmark paradigm (cf. DEM-ICE-FLOE-ARCHIMEDES-SWEEP).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from tensordem.floe_buoyancy import FlatDiskHeaveFloe, flat_disk_draft
from tensordem.buoyancy_wet import WetCouplingConfig

SPEC_PATH = os.path.join(HERE, "case.json")
OUT_DIR = os.path.join(HERE, "artifacts")
MISSION_ID = 31811
ROUND = 1


def main() -> int:
    t0 = time.time()
    spec = json.load(open(SPEC_PATH))
    p = spec["params"]
    R = float(p["radius"])
    T = float(p["thickness"])
    RHO_I = float(p["density_ice"])
    RHO_W = float(p["density_water"])
    G = abs(float(p["gravity"][2]))
    N_STEPS = int(p["integration_steps"])
    Y0 = float(p["initial_position"][2])
    V0 = float(p["initial_velocity"][2])
    REL_TOL = float(spec["tolerance"]["rel_tol"])

    # ------------------------------------------------------------------
    # References, recomputed from first principles (zero hand-copy).
    # Flat disc / vertical cylinder: waterplane is a full circle of
    # radius R at every draft, so Archimedes gives d = (rho_i/rho_w) t
    # exactly, independent of R.
    # ------------------------------------------------------------------
    ratio = RHO_I / RHO_W
    draft_ref = T * ratio
    free_ref = T - draft_ref
    ref_doc = {
        "draft_analytic_m": draft_ref,
        "freeboard_analytic_m": free_ref,
        "density_ratio": ratio,
    }

    # ------------------------------------------------------------------
    # Production dynamics: rigid 1-DOF heave of the flat disk.
    # ------------------------------------------------------------------
    m = RHO_I * math.pi * R ** 2 * T
    K = RHO_W * G * math.pi * R ** 2
    omega_n = math.sqrt(K / m)
    ZETA_TARGET = 0.3
    # zeta = C f_sub / (2 m omega_n) with f_sub = ratio at equilibrium
    C_WET = 2.0 * m * omega_n * ZETA_TARGET / ratio

    def settle(dt: float, y0: float, n_steps: int):
        cfg = WetCouplingConfig(
            enabled=True,
            water_density=RHO_W,
            gravity=G,
            water_level=0.0,
            wet_drag_coeff=C_WET,
            model="2d",
        )
        floe = FlatDiskHeaveFloe(
            radius=R, thickness=T, density_ice=RHO_I, cfg=cfg, dt=dt, y0=y0
        )
        floe.v = V0
        traj = floe.run(n_steps=n_steps, record_every=1)
        y_end = floe.y
        draft = 0.5 * T - y_end
        Fb = floe.buoyancy_force(y_end)
        W = m * G
        force_resid = (Fb - W) / W
        return {
            "y_end_m": y_end,
            "draft_m": draft,
            "freeboard_m": T - draft,
            "submerged_fraction": draft / T,
            "static_force_residual": force_resid,
            "traj": traj,
        }

    # ------------------------------------------------------------------
    # Primary run (spec initial condition, spec step count, dt = 0.002 s)
    # ------------------------------------------------------------------
    DT = 0.002
    T_TOTAL = DT * N_STEPS
    prim = settle(DT, Y0, N_STEPS)
    traj = prim.pop("traj")

    draft_got = prim["draft_m"]
    free_got = prim["freeboard_m"]
    ratio_got = prim["submerged_fraction"]

    rel_err = {
        "draft_analytic": abs(draft_got - draft_ref) / abs(draft_ref),
        "freeboard_analytic": abs(free_got - free_ref) / abs(free_ref),
        "density_ratio": abs(ratio_got - ratio) / abs(ratio),
    }

    # Cross-check: repo analytic anchor (dynamics vs closed form)
    draft_anchor = flat_disk_draft(RHO_I, RHO_W, T)
    anchor_gap = abs(draft_got - draft_anchor) / abs(draft_anchor)

    # ------------------------------------------------------------------
    # Convergence: dt refinement at fixed total time
    # ------------------------------------------------------------------
    conv = []
    for dt in (0.002, 0.001, 0.0005):
        r = settle(dt, Y0, int(round(T_TOTAL / dt)))
        conv.append(
            {
                "dt_s": dt,
                "n_steps": int(round(T_TOTAL / dt)),
                "draft_m": r["draft_m"],
                "draft_rel_err": abs(r["draft_m"] - draft_ref) / abs(draft_ref),
            }
        )

    # ------------------------------------------------------------------
    # Sensitivity: release height (equilibrium must be IC-independent)
    # ------------------------------------------------------------------
    sens = []
    for y0 in (0.0, -0.2, 0.2):
        r = settle(DT, y0, N_STEPS)
        sens.append(
            {
                "y0_m": y0,
                "draft_m": r["draft_m"],
                "draft_rel_err": abs(r["draft_m"] - draft_ref) / abs(draft_ref),
            }
        )
    sens_spread = max(s["draft_m"] for s in sens) - min(s["draft_m"] for s in sens)

    # ------------------------------------------------------------------
    # Gate
    # ------------------------------------------------------------------
    gates = {
        "draft": rel_err["draft_analytic"] <= REL_TOL,
        "freeboard": rel_err["freeboard_analytic"] <= REL_TOL,
        "density_ratio": rel_err["density_ratio"] <= REL_TOL,
    }
    verdict = "PASS" if all(gates.values()) else "FAIL"

    results = {
        "code": spec["code"],
        "mission_id": MISSION_ID,
        "round": ROUND,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "runtime_s": round(time.time() - t0, 2),
        "model": {
            "module": "tensordem.floe_buoyancy.FlatDiskHeaveFloe (RK4, production flat-disk buoyancy kernel)",
            "geometry": "flat circular disc / vertical cylinder, R=0.5 m, t=1.0 m",
            "mass_kg": m,
            "heave_stiffness_N_m": K,
            "natural_period_s": 2.0 * math.pi / omega_n,
            "wet_drag_coeff_N_s_m": C_WET,
            "damping_ratio_target": ZETA_TARGET,
            "dt_s": DT,
            "n_steps": N_STEPS,
            "total_time_s": T_TOTAL,
            "y0_m": Y0,
            "v0_m_s": V0,
        },
        "ref": ref_doc,
        "got": {
            "draft_analytic_m": draft_got,
            "freeboard_analytic_m": free_got,
            "density_ratio": ratio_got,
            "settled_center_height_m": prim["y_end_m"],
            "static_force_residual": prim["static_force_residual"],
        },
        "rel_error": rel_err,
        "tolerance": {"rel_tol": REL_TOL, "quantity": "draft_and_freeboard"},
        "gates": gates,
        "verdict": verdict,
        "cross_check": {
            "flat_disk_draft_anchor_m": draft_anchor,
            "dynamics_vs_anchor_rel_gap": anchor_gap,
        },
        "convergence_dt": conv,
        "sensitivity_y0": sens,
        "sensitivity_spread_m": sens_spread,
        "trajectory": {
            # downsampled 10x for storage (full 10000-point series drives the
            # figures at generation time; 1000 points are visually identical)
            "t_s": [float(x) for x in traj.t[::10]],
            "y_m": [float(x) for x in traj.y[::10]],
            "draft_m": [float(0.5 * T - y) for y in traj.y[::10]],
        },
        "notes": (
            "Spec 'physics' sentence has draft/freeboard swapped; the ref values "
            "(draft=0.8946=h*rho_i/rho_w, freeboard=0.1054=h*(1-rho_i/rho_w)) are "
            "the correct Archimedes values and were used as the gate (verified "
            "independently, see case.json ref_verification). Spec dt was null: "
            "dt=0.002 s chosen (RK4, ~10.5 heave periods in 10000 steps). Wet drag "
            "zeta~0.3 damps the transient only; the equilibrium is drag-independent. "
            "Spec suggested_command (python -m tensordem.floe_buoyancy) does not "
            "exist (module has no CLI); this run.py follows the repo benchmark "
            "paradigm (cf. DEM-ICE-FLOE-ARCHIMEDES-SWEEP)."
        ),
    }

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "results.json"), "w") as fh:
        json.dump(results, fh, indent=1, default=float)

    verdict_doc = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "ref": ref_doc,
        "got": {
            "draft_analytic_m": draft_got,
            "freeboard_analytic_m": free_got,
            "density_ratio": ratio_got,
            "settled_center_height_m": prim["y_end_m"],
            "static_force_residual": prim["static_force_residual"],
        },
        "rel_error": rel_err,
        "tolerance": {"rel_tol": REL_TOL, "quantity": "draft_and_freeboard"},
        "repro_cmd": "PYTHONPATH=src python benchmarks/DEM-ICE-FLOE-ARCHIMEDES-DRAFT/run.py",
        "artifacts": [
            "benchmarks/DEM-ICE-FLOE-ARCHIMEDES-DRAFT/artifacts/results.json",
            "benchmarks/DEM-ICE-FLOE-ARCHIMEDES-DRAFT/artifacts/fig_settling.png",
            "benchmarks/DEM-ICE-FLOE-ARCHIMEDES-DRAFT/artifacts/fig_convergence.png",
        ],
        "notes": results["notes"],
    }
    with open(os.path.join(HERE, "verdict.json"), "w") as fh:
        json.dump(verdict_doc, fh, indent=1)

    print(
        json.dumps(
            {
                "verdict": verdict,
                "draft_got": draft_got,
                "draft_ref": draft_ref,
                "free_got": free_got,
                "free_ref": free_ref,
                "rel_error": rel_err,
                "runtime_s": results["runtime_s"],
            },
            indent=1,
        )
    )
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
