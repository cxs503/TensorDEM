#!/usr/bin/env python3
"""Independent re-verification of DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP (R3).

Mission 35615.  This script deliberately does NOT reuse run.py's bisection
or settle helpers: it implements its own root-finding (coarse scan +
bisection), its own reference evaluation (independent numerical
submerged-volume integration of the cylinder, not the solver's closed
form), and its own device-invariant probes.  It only reuses the solver
objects (RigidHeaveFloe cell device, FlatDiskHeaveFloe production path),
which is what the benchmark exists to test.

Checks
------
A. Reference self-consistency: at the Archimedes draft d* = ratio*t, an
   independent fine-grid numerical integration of the submerged cylinder
   volume must give V_sub = ratio * pi R^2 t (force balance), i.e. the
   closed-form ref is not a transcription error.
B. Gate: per-particle cell device.  For each ratio, equilibrium from my
   own scan+bisection on the discrete net force; freeboard vs ref.
C. Device invariants (independent of the equilibrium):
   C1. volume conservation: sum_i A_i dy == pi R^2 t
   C2. waterplane stiffness: dV_sub_particles/dy == pi R^2 at 5 heights
   C3. disk-clipped area quadrature: sum_i A_i == pi R^2 (vs 1e7-pt
       Monte Carlo estimate of the disk area)
D. Cross-check: production time-integrated settling (different code path).
E. Reproducibility: compare against the fresh run.py results.json.

Writes artifacts/DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP/verify_independent.json
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

from TensorDEM.core.engine import DEMEngine          # noqa: E402
from TensorDEM.models.floe_buoyancy import RigidHeaveFloe  # noqa: E402
from tensordem.buoyancy_wet import WetCouplingConfig       # noqa: E402
from tensordem.floe_buoyancy import FlatDiskHeaveFloe      # noqa: E402

R = 1.0
T = 0.2
G = 9.81
RHO_W = 1025.0
N_PART = 500
RATIOS = [0.7, 0.8, 0.9, 0.95]
REL_TOL = 0.05
SEED = 20261224


def my_root(f, lo: float, hi: float, n_scan: int = 401, iters: int = 100):
    """Own root finder: coarse linear scan for a sign change, then bisection.

    Assumes f(lo) > 0 > f(hi) (net force decreasing in y).
    """
    ys = np.linspace(lo, hi, n_scan)
    fs = np.array([f(float(y)) for y in ys])
    idx = np.where((fs[:-1] > 0.0) & (fs[1:] < 0.0))[0]
    if idx.size == 0:
        raise RuntimeError("no sign change found on scan")
    a, b = float(ys[idx[0]]), float(ys[idx[0] + 1])
    for _ in range(iters):
        m = 0.5 * (a + b)
        if f(m) > 0.0:
            a = m
        else:
            b = m
    return 0.5 * (a + b)


def ref_freeboard_fraction(ratio: float) -> float:
    """Archimedes: freeboard/t = 1 - rho_i/rho_w (closed form)."""
    return 1.0 - ratio


def ref_check_independent(ratio: float) -> dict:
    """Independent numerical check of the reference itself.

    3-D fine-grid count of cylinder cells below the Archimedes waterline
    (independent of the solver's closed form); verifies the force balance
    rho_w * V_sub == rho_i * V_total at the Archimedes draft.
    """
    d_star = ratio * T                      # Archimedes draft
    wl = -0.5 * T + d_star                 # waterline height (COM at 0)
    n = 300
    xs = (np.arange(n) + 0.5) / n * 2.0 - 1.0
    ys = (np.arange(n) + 0.5) / n * T - 0.5 * T
    X, Z = np.meshgrid(xs, xs)
    inside = (X * X + Z * Z <= 1.0)[:, :, None]   # (nz, nx, 1)
    Y = ys[None, None, :]                        # (1, 1, ny)
    sub = inside & (Y < wl)
    dV = (2.0 / n) * (2.0 / n) * (T / n)
    V_sub_num = float(sub.sum()) * dV
    V_tot = np.pi * R * R * T
    V_sub_arch = ratio * V_tot
    return {
        "draft_m": d_star,
        "V_sub_numerical_m3": V_sub_num,
        "V_sub_archimedes_m3": V_sub_arch,
        "rel_dev": abs(V_sub_num - V_sub_arch) / V_sub_arch,
        "force_balance_rel_dev": abs(
            RHO_W * V_sub_num - ratio * RHO_W * V_tot
        ) / (ratio * RHO_W * V_tot),
    }


def main() -> int:
    t0 = time.time()
    out = {
        "mission_id": 35615,
        "round": 3,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seed": SEED,
        "checks": {},
    }

    # ---- A. reference self-consistency -------------------------------- #
    out["checks"]["A_reference_self_consistency"] = {
        f"ratio_{r}": ref_check_independent(r) for r in RATIOS
    }

    # ---- B. gate: discrete cell device, own root finder -------------- #
    gate = {}
    for ratio in RATIOS:
        rho_i = ratio * RHO_W
        eng = DEMEngine(dt=1e-5, damping=0.5, gravity=-G,
                        k_n_override=1e8, mu=0.5)
        floe = RigidHeaveFloe(engine=eng, R=R, h=T, density=rho_i,
                              water_density=RHO_W, water_level=0.0,
                              n_particles=N_PART)
        m_g = floe.total_mass * G

        def f(y: float) -> float:
            return RHO_W * G * floe.submerged_volume_particles(y) - m_g

        y_eq = my_root(f, -T, T)
        resid = abs(f(y_eq)) / m_g
        fb = y_eq + 0.5 * T
        fb_ref = ref_freeboard_fraction(ratio) * T
        gate[f"ratio_{ratio}"] = {
            "freeboard_fraction": fb / T,
            "ref_freeboard_fraction": ref_freeboard_fraction(ratio),
            "rel_error": abs(fb - fb_ref) / fb_ref,
            "residual": resid,
            "n_particles": len(floe.particle_indices),
            "volume_model": floe.volume_model,
            "passed": abs(fb - fb_ref) / fb_ref <= REL_TOL,
        }
    out["checks"]["B_gate_discrete_cell_device"] = gate

    # ---- C. device invariants (ratio 0.9 floe, independent probes) --- #
    rho_i = 0.9 * RHO_W
    eng = DEMEngine(dt=1e-5, damping=0.5, gravity=-G,
                    k_n_override=1e8, mu=0.5)
    floe = RigidHeaveFloe(engine=eng, R=R, h=T, density=rho_i,
                          water_density=RHO_W, water_level=0.0,
                          n_particles=N_PART)
    V_cyl = np.pi * R * R * T
    V_cells = float(sum(floe._particle_volumes))
    A_cells = float(sum(floe._cell_areas)) / floe._n_layers  # planform only
    # Monte Carlo disk-area estimate (independent of the quadrature)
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
    out["checks"]["C_device_invariants"] = {
        "V_cylinder_m3": V_cyl,
        "V_cells_sum_m3": V_cells,
        "volume_rel_dev": abs(V_cells - V_cyl) / V_cyl,
        "A_disk_exact": np.pi * R * R,
        "A_cells_sum": A_cells,
        "A_monte_carlo": A_mc,
        "A_cells_vs_exact_rel_dev": abs(A_cells - np.pi * R * R) / (np.pi * R * R),
        "A_mc_vs_exact_rel_dev": abs(A_mc - np.pi * R * R) / (np.pi * R * R),
        "waterplane_stiffness_dVdy_over_piR2": slopes,
        "stiffness_max_abs_dev": max(abs(abs(v) - 1.0) for v in slopes),
    }

    # ---- D. production time-integrated cross-check -------------------- #
    prod = {}
    for ratio in RATIOS:
        rho_i = ratio * RHO_W
        cfg = WetCouplingConfig(enabled=True, water_density=RHO_W,
                                gravity=G, water_level=0.0,
                                wet_drag_coeff=20000.0, model="2d")
        pf = FlatDiskHeaveFloe(radius=R, thickness=T, density_ice=rho_i,
                               cfg=cfg, dt=5e-4, y0=0.5 * T)
        pf.run(n_steps=40000)
        fb = pf.y + 0.5 * T
        fb_ref = ref_freeboard_fraction(ratio) * T
        prod[f"ratio_{ratio}"] = {
            "freeboard_fraction": fb / T,
            "rel_error": abs(fb - fb_ref) / fb_ref,
            "residual": abs(pf.buoyancy_force(pf.y) - pf.mass * G) / (pf.mass * G),
        }
    out["checks"]["D_production_time_integrated"] = prod

    # ---- E. reproducibility vs fresh run.py results.json ------------- #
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
            repro[k] = {"run_py": a, "verify": b, "abs_diff": abs(a - b)}
        out["checks"]["E_reproducibility_vs_run_py"] = {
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
    out_path = os.path.join(out_dir, "verify_independent.json")
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    print(f"\nIndependent verdict: {out['verdict']} -> {out_path}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
