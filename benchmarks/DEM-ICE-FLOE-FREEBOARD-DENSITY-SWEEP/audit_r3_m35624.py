#!/usr/bin/env python3
"""Independent R3 audit (mission 35624) of DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP.

Re-verifies the m35615 R3 PASS claim.  This audit deliberately uses a
THIRD root-finding path (scipy.optimize.brentq) that neither run.py
(static bisection) nor verify_independent.py (own scan+bisection) uses,
plus an independent closed-form reference evaluation and an independent
check of the cell-device exactness (disk-clipped area quadrature vs a
Monte-Carlo disk-area estimate and vs the exact pi R^2).

Checks
------
A. Reference: freeboard_fraction = 1 - rho_i/rho_w (Archimedes), evaluated
   independently here (not read from any JSON).
B. Gate: equilibrium of the discrete per-particle cell device found with
   scipy.optimize.brentq on the net force F(y) = rho_w g V_sub(y) - m g;
   freeboard vs the independent Archimedes reference.
C. Cell-device exactness (independent of the equilibrium):
   C1. sum of cell volumes == cylinder volume (rel dev)
   C2. sum of per-layer clipped cell areas == pi R^2 (rel dev)
   C3. Monte-Carlo disk-area estimate (2e6 pts) vs pi R^2
   C4. waterplane stiffness dV_sub/dy == pi R^2 at 5 heights
D. Reproducibility: fresh run.py results.json vs this audit's brentq
   freeboards (max abs diff).
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

from TensorDEM.core.engine import DEMEngine          # noqa: E402
from TensorDEM.models.floe_buoyancy import RigidHeaveFloe  # noqa: E402

R = 1.0
T = 0.2
G = 9.81
RHO_W = 1025.0
N_PART = 500
RATIOS = [0.7, 0.8, 0.9, 0.95]
REL_TOL = 0.05
SEED = 20261224


def ref_freeboard_fraction(ratio: float) -> float:
    """Independent Archimedes reference: fb/t = 1 - rho_i/rho_w."""
    return 1.0 - ratio


def make_floe(ratio: float) -> RigidHeaveFloe:
    eng = DEMEngine(dt=1e-5, damping=0.5, gravity=-G,
                    k_n_override=1e8, mu=0.5)
    return RigidHeaveFloe(engine=eng, R=R, h=T, density=ratio * RHO_W,
                          water_density=RHO_W, water_level=0.0,
                          n_particles=N_PART)


def main() -> int:
    t0 = time.time()
    out = {
        "mission_id": 35624,
        "round": 3,
        "audit_of": 35615,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "root_finder": "scipy.optimize.brentq (independent of run.py and "
                       "verify_independent.py)",
        "checks": {},
    }

    # ---- A. independent reference ------------------------------------ #
    out["checks"]["A_reference"] = {
        f"ratio_{r}": {
            "freeboard_fraction_ref": ref_freeboard_fraction(r),
            "freeboard_ref_m": ref_freeboard_fraction(r) * T,
        }
        for r in RATIOS
    }

    # ---- B. gate with brentq ----------------------------------------- #
    gate = {}
    for ratio in RATIOS:
        rho_i = ratio * RHO_W
        floe = make_floe(ratio)
        m_g = floe.total_mass * G

        def f(y: float) -> float:
            return RHO_W * G * floe.submerged_volume_particles(y) - m_g

        # net force is monotone decreasing in y (buoyancy grows as y drops)
        y_eq = brentq(f, -T, T, xtol=1e-14, rtol=1e-14)
        resid = abs(f(y_eq)) / m_g
        fb = y_eq + 0.5 * T
        fb_ref = ref_freeboard_fraction(ratio) * T
        fb_frac = fb / T
        rel = abs(fb - fb_ref) / fb_ref
        gate[f"ratio_{ratio}"] = {
            "freeboard_fraction": fb_frac,
            "ref_freeboard_fraction": ref_freeboard_fraction(ratio),
            "rel_error": rel,
            "residual": resid,
            "n_particles": len(floe.particle_indices),
            "volume_model": floe.volume_model,
            "passed": rel <= REL_TOL,
        }
    out["checks"]["B_gate_brentq"] = gate

    # ---- C. cell-device exactness (ratio 0.9) ------------------------ #
    floe = make_floe(0.9)
    V_cyl = np.pi * R * R * T
    V_cells = float(sum(floe._particle_volumes))
    A_cells_layer = float(sum(floe._cell_areas)) / floe._n_layers
    rng = np.random.default_rng(SEED)
    m = 2_000_000
    px, pz = rng.uniform(-R, R, m), rng.uniform(-R, R, m)
    A_mc = float((px * px + pz * pz <= R * R).mean()) * (2 * R) ** 2
    h = 1e-5
    ys = [-0.09, -0.05, 0.0, 0.05, 0.09]
    slopes = []
    for y in ys:
        s = (floe.submerged_volume_particles(y - h)
             - floe.submerged_volume_particles(y + h)) / (2 * h)
        slopes.append(s / (np.pi * R * R))
    out["checks"]["C_cell_device_exactness"] = {
        "V_cylinder_m3": V_cyl,
        "V_cells_sum_m3": V_cells,
        "volume_rel_dev": abs(V_cells - V_cyl) / V_cyl,
        "A_disk_exact_m2": np.pi * R * R,
        "A_cells_layer_sum_m2": A_cells_layer,
        "A_cells_vs_exact_rel_dev": abs(A_cells_layer - np.pi * R * R)
        / (np.pi * R * R),
        "A_monte_carlo_m2": A_mc,
        "A_mc_vs_exact_rel_dev": abs(A_mc - np.pi * R * R) / (np.pi * R * R),
        "waterplane_stiffness_dVdy_over_piR2": slopes,
        "stiffness_max_abs_dev": max(abs(abs(v) - 1.0) for v in slopes),
    }

    # ---- D. reproducibility vs fresh run.py -------------------------- #
    res_path = os.path.join(ROOT, "artifacts",
                            "DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP",
                            "results.json")
    if os.path.exists(res_path):
        with open(res_path) as fh:
            res = json.load(fh)
        repro = {}
        for ratio in RATIOS:
            k = f"ratio_{ratio}"
            a = res["got"][k]["freeboard_fraction_discrete"]
            b = gate[k]["freeboard_fraction"]
            repro[k] = {"run_py": a, "brentq": b, "abs_diff": abs(a - b)}
        out["checks"]["D_reproducibility_vs_run_py"] = {
            "run_py_verdict": res["verdict"],
            "freeboard_fraction_diffs": repro,
        }

    # ---- overall ------------------------------------------------------ #
    all_pass = all(v["passed"] for v in gate.values())
    out["runtime_s"] = round(time.time() - t0, 2)
    out["verdict"] = "PASS" if all_pass else "FAIL"
    out_dir = os.path.join(ROOT, "artifacts",
                           "DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "audit_r3_m35624.json")
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    print(f"\nAudit verdict: {out['verdict']} -> {out_path}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
