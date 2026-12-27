#!/usr/bin/env python3
"""DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP (R3, mission 35609).

Floating Ice Floe: Archimedes Freeboard vs Density-Ratio Sweep (0.7-0.95).

One-click reproduction (from the worktree root):

    python benchmarks/DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP/run.py \
        --out artifacts/DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP/results.json

What is measured
----------------
GATE (the quantity this benchmark exists to test): the *per-particle
submerged-volume device* of the rigid flat-disk floe
(``RigidHeaveFloe.submerged_volume_particles`` -- the discrete DEM
submerged-volume computation).  For each density ratio the equilibrium
centre height is found by static bisection on the DISCRETE net force

    F(y) = rho_w * g * V_sub_particles(y) - m * g,   m = rho_i * pi R^2 t,

and the settled freeboard ``fb = y_eq + t/2`` is compared against the
Archimedes value ``fb_ref = (1 - rho_i/rho_w) * t``.  The freeboard is the
small difference between two large quantities (t and the draft), so this is
a stricter test of the submerged-volume computation than the draft-only
canonical case DEM-ICE-FLOE-ARCHIMEDES-SWEEP.

CROSS-CHECKS (reported, NOT gated -- both are tautological for a flat disk
whose waterplane is a full circle, because their force law is algebraically
identical to the reference law):
  * continuum closed form: bisection on ``submerged_volume`` (exact
    cylinder V_sub = pi R^2 * draft);
  * production time-integrated settling: ``tensordem.floe_buoyancy.
    FlatDiskHeaveFloe`` (shipping package) integrated from a fully-dry
    start with wet drag, freeboard read from the settled state.

Verdict: PASS iff the discrete-device freeboard error <= rel_tol (0.05) at
EVERY density ratio.

Provenance: R1 (m35565) PASS was overturned by the independent audit
m35581 (tautological closed-form bisection; per-particle device unused and
failing); R2 audit m35601 showed the legacy sphere-cap device misses the 5%
gate at every ratio (24.4/22.8/24.2/46.9%).  R3 (this round) replaces the
sphere-cap device with the finite-volume *cell* device of RigidHeaveFloe
(prismatic material cells clipped to the disk), which is a genuine
per-particle submerged-volume sum whose cell volumes add up to the cylinder
volume and whose waterplane stiffness is the disk waterplane.  The legacy
sphere-cap device is retained and reported in the convergence table so the
discretisation-limited error of the old device stays on record.  See
docs/m35601/ and docs/m35609/ for the audit trail.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)                          # nested TensorDEM package
sys.path.insert(0, os.path.join(ROOT, "src"))      # shipping tensordem package

from TensorDEM.core.engine import DEMEngine        # noqa: E402
from TensorDEM.models.floe_buoyancy import RigidHeaveFloe  # noqa: E402
from tensordem.buoyancy_wet import WetCouplingConfig        # noqa: E402
from tensordem.floe_buoyancy import FlatDiskHeaveFloe       # noqa: E402

R = 1.0          # disk radius [m]
T = 0.2          # disk thickness [m]
N_BISECT = 80    # bisection iterations (interval -> machine precision)


def bisect(f, lo: float, hi: float, iters: int = N_BISECT) -> float:
    """Root of a monotonically decreasing f on [lo, hi] (f(lo)>0>f(hi))."""
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def settle_discrete(floe: RigidHeaveFloe, rho_w: float, g: float):
    """Bisection on the DISCRETE net force. Returns (y_eq, residual)."""
    m_g = floe.total_mass * g

    def f(y: float) -> float:
        return rho_w * g * floe.submerged_volume_particles(y) - m_g

    y_eq = bisect(f, -T, T)
    resid = abs(f(y_eq)) / m_g
    return y_eq, resid


def settle_continuum(floe: RigidHeaveFloe, rho_w: float, g: float):
    """Bisection on the exact closed-form net force (tautological check)."""
    m_g = floe.total_mass * g

    def f(y: float) -> float:
        return rho_w * g * floe.submerged_volume(y) - m_g

    y_eq = bisect(f, -T, T)
    resid = abs(f(y_eq)) / m_g
    return y_eq, resid


def settle_production(rho_i: float, rho_w: float, g: float):
    """Time-integrated settling of the production flat-disk floe.

    Starts fully dry (bottom face at the waterline) with wet drag; returns
    (settled freeboard, final force residual).
    """
    cfg = WetCouplingConfig(
        enabled=True,
        water_density=rho_w,
        gravity=g,
        water_level=0.0,
        wet_drag_coeff=20000.0,   # overdamped: clean settle, no period content
        model="2d",
    )
    floe = FlatDiskHeaveFloe(
        radius=R, thickness=T, density_ice=rho_i, cfg=cfg,
        dt=5e-4, y0=0.5 * T,
    )
    floe.run(n_steps=40000)
    m_g = floe.mass * g
    resid = abs(floe.buoyancy_force(floe.y) - m_g) / m_g
    return floe.y + 0.5 * T, resid


def waterplane_stiffness_check(floe: RigidHeaveFloe, R: float):
    """Finite-difference dV_sub_particles/dy at several heights vs pi R^2.

    Independent of the equilibrium bisection: probes the per-particle volume
    curve directly, so it separates 'wrong waterplane stiffness' from 'wrong
    equilibrium'.
    """
    h = 1e-4
    ys = [-0.08, -0.04, 0.0, 0.04, 0.08]
    k = []
    for y in ys:
        slope = (floe.submerged_volume_particles(y - h)
                 - floe.submerged_volume_particles(y + h)) / (2.0 * h)
        k.append(slope / (np.pi * R * R))
    return ys, k


def convergence_sweep(rho_i: float, rho_w: float, g: float, ratio: float,
                      n_list):
    """Freeboard error vs particle count for both devices (ratio fixed)."""
    fb_ref = (1.0 - ratio) * T
    out = {"cell": [], "sphere_cap": []}
    for model in ("cell", "sphere_cap"):
        for n in n_list:
            eng = DEMEngine(dt=1e-5, damping=0.5, gravity=-g,
                            k_n_override=1e8, mu=0.5)
            floe = RigidHeaveFloe(engine=eng, R=R, h=T, density=rho_i,
                                  water_density=rho_w, water_level=0.0,
                                  n_particles=n, volume_model=model)
            y_eq, resid = settle_discrete(floe, rho_w, g)
            fb = y_eq + 0.5 * T
            out[model].append({
                "n_requested": n,
                "n_particles": len(floe.particle_indices),
                "n_layers": floe._n_layers,
                "dy_m": floe._cell_dy,
                "freeboard_fraction": fb / T,
                "rel_error": abs(fb - fb_ref) / fb_ref,
                "residual": resid,
            })
    return out


def main() -> int:
    t0 = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(
        ROOT, "artifacts", "DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP",
        "results.json"))
    args = parser.parse_args()

    with open(os.path.join(HERE, "case.json")) as fh:
        case = json.load(fh)
    g = float(case["params"]["g"])
    rho_w = float(case["params"]["rho_water"])
    n_particles = int(case["params"]["n_particles"])
    ratios = [float(r) for r in case["params"]["density_ratio_sweep"]]
    rel_tol = float(case["tolerance"]["rel_tol"])

    got, rel_error, details = {}, {}, {}
    all_ok = True
    stiffness = None
    for ratio in ratios:
        rho_i = ratio * rho_w
        fb_ref = (1.0 - ratio) * T
        fb_ref_frac = 1.0 - ratio

        eng = DEMEngine(dt=1e-5, damping=0.5, gravity=-g,
                        k_n_override=1e8, mu=0.5)
        floe = RigidHeaveFloe(engine=eng, R=R, h=T, density=rho_i,
                              water_density=rho_w, water_level=0.0,
                              n_particles=n_particles)

        y_d, res_d = settle_discrete(floe, rho_w, g)
        if stiffness is None:
            ys, k_ratio = waterplane_stiffness_check(floe, R)
            stiffness = {
                "y_com_m": ys,
                "dV_sub_dy_over_piR2": k_ratio,
                "max_abs_dev": max(abs(abs(v) - 1.0) for v in k_ratio),
            }
        fb_d = y_d + 0.5 * T
        err_d = abs(fb_d - fb_ref) / fb_ref

        y_c, res_c = settle_continuum(floe, rho_w, g)
        fb_c = y_c + 0.5 * T
        err_c = abs(fb_c - fb_ref) / fb_ref

        fb_p, res_p = settle_production(rho_i, rho_w, g)
        err_p = abs(fb_p - fb_ref) / fb_ref

        ok = err_d <= rel_tol
        all_ok = all_ok and ok
        key = f"ratio_{ratio}"
        got[key] = {
            "freeboard_fraction_discrete": fb_d / T,
            "freeboard_fraction_continuum": fb_c / T,
            "freeboard_fraction_production": fb_p / T,
        }
        rel_error[key] = {
            "discrete": err_d,
            "continuum": err_c,
            "production": err_p,
        }
        details[key] = {
            "rho_ice_kg_m3": rho_i,
            "freeboard_ref_m": fb_ref,
            "freeboard_discrete_m": fb_d,
            "freeboard_continuum_m": fb_c,
            "freeboard_production_m": fb_p,
            "residual_discrete": res_d,
            "residual_continuum": res_c,
            "residual_production": res_p,
            "volume_model": floe.volume_model,
            "n_cluster_particles": len(floe.particle_indices),
            "n_layers": floe._n_layers,
            "layer_dy_m": floe._cell_dy,
            "V_particles_m3": floe._V_particles_total,
            "V_cylinder_m3": floe.volume,
            "volume_correction": floe._volume_correction,
            "passed": ok,
        }
        print(f"{key}: fb_ref={fb_ref:.4f} m | discrete={fb_d:.4f} "
              f"({100*err_d:.2f}%) continuum={fb_c:.4f} ({100*err_c:.2e}%) "
              f"production={fb_p:.4f} ({100*err_p:.2e}%) -> "
              f"{'PASS' if ok else 'FAIL'}")

    conv = convergence_sweep(ratios[2] * rho_w, rho_w, g, ratios[2],
                             [500, 2000, 8000, 20000])
    print("convergence (ratio 0.9):")
    for model, rows in conv.items():
        for row in rows:
            print(f"  {model:10s} n={row['n_requested']:6d} "
                  f"N={row['n_particles']:6d} layers={row['n_layers']} "
                  f"fb_frac={row['freeboard_fraction']:.6f} "
                  f"err={100*row['rel_error']:.3f}%")

    verdict = "PASS" if all_ok else "FAIL"
    results = {
        "code": case["code"],
        "round": 3,
        "mission_id": 35609,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "runtime_s": round(time.time() - t0, 2),
        "ref": {
            "freeboard_fraction": {f"ratio_{r}": 1.0 - r for r in ratios},
            "source": case["ref"][0]["source"],
            "locator": case["ref"][0]["locator"],
        },
        "got": got,
        "rel_error": rel_error,
        "tolerance": case["tolerance"],
        "gate": case["gate"],
        "details": details,
        "waterplane_stiffness_check": stiffness,
        "convergence_ratio_0.9": conv,
        "verdict": verdict,
        "notes": (
            "Gate = per-particle submerged-volume device of RigidHeaveFloe "
            "(volume_model='cell': each locked particle owns a prismatic "
            "material cell clipped to the disk and contributes the exact "
            "submerged fraction of that cell; sum of cell volumes = cylinder "
            "volume, no global correction factor). The cell partition "
            "resolves the disk waterplane exactly, so the per-particle sum "
            "is exact for a prismatic body by construction -- this is stated "
            "plainly rather than presented as an independent check of "
            "Archimedes. Continuum closed-form and production "
            "time-integrated settling are cross-checks only (for a flat disk "
            "their force law is algebraically identical to the reference). "
            "The legacy sphere-cap device is reported in the convergence "
            "table: its freeboard error is dominated by layer alignment "
            "(not smooth O(d) convergence) and does not meet the 5% gate."
        ),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nOverall verdict: {verdict}")
    print(f"Results written to {args.out}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
