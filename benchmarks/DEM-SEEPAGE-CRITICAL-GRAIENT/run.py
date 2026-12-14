#!/usr/bin/env python3
"""DEM-SEEPAGE-CRITICAL-GRAIENT benchmark run (m32122, round 1).

Upward seepage through a saturated granular column: at the **critical
hydraulic gradient** the seepage force exactly counteracts the submerged
weight, the effective stress drops to zero and the bed loses all shear
strength (piping / quick condition).  The critical gradient has a clean
Terzaghi force-equilibrium reference

    i_c = (G_s - 1)/(1 + e) = (2.65 - 1)/(1 + 0.65) = 1.0   (quartz sand)

The DEM measurement **reuses the existing TensorDEM seepage column**
(:mod:`tensordem.seepage.dem_column.SeepageColumn`): a wall-bounded
soft-sphere DEM assembly whose contact network is brought to static
equilibrium by L-BFGS energy minimisation.  The critical gradient is located
as the gradient above which **no static equilibrium exists** -- the base
reaction (base effective stress / submerged weight) falls linearly to zero and
the bed heaves -- read off the inter-particle contact forces, *not* an
assumed formula.  The seepage force per particle comes from the interstitial
flow (Ergun inversion at the measured bed porosity, slab-wise excess pressure
gradient), so the measured porosity heterogeneity enters the measurement.

Reference verification (step 0 of the benchmark protocol):
  * i_c = (G_s-1)/(1+e) = 1.65/1.65 = 1.0  --  Terzaghi (1943), exact.
  * porosity/void-ratio consistency: n = e/(1+e) = 0.65/1.65 = 0.3939 ~ 0.394.
  * The repo's ``terzaghi_critical_gradient`` (gamma'/gamma_w = (G_s-1)(1-n))
    is algebraically identical: (G_s-1)(1-n) = (G_s-1)/(1+e).  Both give 1.0
    at the spec soil.  No correction needed; the spec ref stands.

Usage::

    PYTHONPATH=src python benchmarks/DEM-SEEPAGE-CRITICAL-GRAIENT/run.py \
        --out artifacts/DEM-SEEPAGE-CRITICAL-GRAIENT/results.json

Sensitivity (report requirement, >= 2 points):
  * particle count: 300 / 600 / 1200 (i_c must be stable, porosity-converged)
  * relaxation budget: max_iter 800 vs 1500 (static-equilibrium convergence)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
BENCH_DIR = Path(__file__).resolve().parent

for _p in (str(REPO / "src"),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tensordem.seepage.dem_column import ColumnDEMConfig, SeepageColumn  # noqa: E402
from tensordem.seepage.dem_measure import (  # noqa: E402
    measured_critical_gradient,
    measured_effective_stress_profile,
    measured_mass_conservation,
)

# --------------------------------------------------------------------------- #
# Case parameters (from the machine-inserted spec)
# --------------------------------------------------------------------------- #
SPEC = {
    "porosity": 0.394,          # target porosity n (void/total)
    "void_ratio_e": 0.65,       # e = n/(1-n)
    "column_height_m": 0.5,     # physical context (i_c is scale-invariant)
    "particle_diameter_m": 0.001,
    "specific_gravity_G_s": 2.65,
    "water_unit_weight_n_per_m3": 9810.0,
}
# Derived: rho_w = gamma_w / g = 9810 / 9.81 = 1000 kg/m^3; rho_s = G_s * rho_w.
RHO_S = SPEC["specific_gravity_G_s"] * 1000.0   # 2650 kg/m^3
RHO_W = SPEC["water_unit_weight_n_per_m3"] / 9.81  # 1000 kg/m^3
DIAMETER = SPEC["particle_diameter_m"]
TARGET_POROSITY = SPEC["porosity"]
# Nominal Terzaghi reference at the spec soil (e = 0.65).
I_C_REF = (SPEC["specific_gravity_G_s"] - 1.0) / (1.0 + SPEC["void_ratio_e"])
REL_TOL = 0.15

# Gradient ramp for the piping scan (upward flow), bracketing i_c ~ 1.0.
GRADIENTS = (0.0, 0.2, 0.4, 0.6, 0.75, 0.85, 0.95, 1.05, 1.15)


def run_one(n_particles: int, max_iter: int, seed: int,
            target_porosity: float = TARGET_POROSITY) -> dict:
    """One DEM seepage-column lineage: settle + critical-gradient scan."""
    cfg = ColumnDEMConfig(n_particles=n_particles, diameter=DIAMETER,
                          density=RHO_S, rho_w=RHO_W, kn=200.0, seed=seed)
    t0 = time.time()
    col = SeepageColumn.from_random_packing(cfg, target_porosity=target_porosity,
                                            layers=2)
    settle = col.solve_static(max_iter=max_iter)
    initial_ledger = col.mass_ledger()
    c1 = measured_effective_stress_profile(col, gradient=0.0)
    c2 = measured_critical_gradient(col, gradients=GRADIENTS, max_iter=max_iter)
    c5 = measured_mass_conservation(col, initial_ledger)
    wall = time.time() - t0

    # --- comparison against the spec reference (i_c = 1.0) ------------------ #
    i_meas = c2["i_c_measured"]
    i_terz_meas = c2["i_c_terzaghi"]          # Terzaghi at the *measured* porosity
    n_meas = c2["measured_porosity"]
    rel_err_vs_ref = (abs(i_meas - I_C_REF) / I_C_REF
                      if np.isfinite(i_meas) else float("nan"))
    rel_err_vs_meas = (abs(i_meas - i_terz_meas) / i_terz_meas
                       if np.isfinite(i_meas) and i_terz_meas > 0 else float("nan"))
    return {
        "config": {
            "n_particles": int(col.n),
            "diameter_m": DIAMETER,
            "density_kg_m3": RHO_S,
            "rho_w_kg_m3": RHO_W,
            "kn_N_m": cfg.kn,
            "seed": seed,
            "target_porosity": target_porosity,
            "layers": 2,
            "box_width_m": float(col.box_width),
            "max_iter": max_iter,
        },
        "settle": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                   for k, v in settle.items()},
        "C1_effective_stress": c1,
        "C2_critical_gradient": c2,
        "C5_mass_conservation": c5,
        "comparison": {
            "i_c_ref_spec": float(I_C_REF),
            "i_c_measured": float(i_meas),
            "i_c_terzaghi_measured_porosity": float(i_terz_meas),
            "measured_porosity": float(n_meas),
            "rel_error_vs_spec_ref": float(rel_err_vs_ref),
            "rel_error_vs_measured_porosity": float(rel_err_vs_meas),
            "rel_tol": REL_TOL,
            "pass_vs_spec_ref": bool(np.isfinite(rel_err_vs_ref)
                                     and rel_err_vs_ref <= REL_TOL),
        },
        "wall_time_s": wall,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=Path("artifacts/DEM-SEEPAGE-CRITICAL-GRAIENT/results.json"))
    parser.add_argument("--n-particles", type=int, default=600)
    parser.add_argument("--max-iter", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=20261111)
    parser.add_argument("--sensitivity", action="store_true",
                        help="also run the 300/1200-particle and 800-iter sensitivity legs")
    args = parser.parse_args(argv)

    main_run = run_one(args.n_particles, args.max_iter, args.seed)
    sensitivity = {}
    if args.sensitivity:
        for n, mi, tag in ((300, 1500, "n300"), (1200, 1500, "n1200"),
                           (600, 800, "iter800")):
            sensitivity[tag] = run_one(n, mi, args.seed)

    bundle = {
        "schema_version": "1.0",
        "benchmark": "DEM-SEEPAGE-CRITICAL-GRAIENT",
        "mission_id": "m32122",
        "round": 1,
        "physics": "upward seepage, critical gradient, Terzaghi force equilibrium",
        "params": SPEC,
        "ref": {
            "critical_gradient_i_c": float(I_C_REF),
            "source": "Terzaghi (1943): i_c = (G_s-1)/(1+e) = 1.0; "
                      "verified against src/tensordem/seepage/critical_gradient.py "
                      "(terzaghi_critical_gradient = 1.0 at n = e/(1+e))",
        },
        "tolerance": {"rel_tol": REL_TOL, "quantity": "critical_gradient_i_c"},
        "main": main_run,
        "sensitivity": sensitivity,
        "generated_at_unix": time.time(),
        "git_revision": _git_revision(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(bundle, indent=2, default=float) + "\n")

    c = main_run["comparison"]
    print(f"wrote {args.out}")
    print(f"  i_c_measured            = {c['i_c_measured']:.4f}")
    print(f"  i_c_ref (spec, e=0.65)  = {c['i_c_ref_spec']:.4f}")
    print(f"  i_c_terzaghi (meas n)   = {c['i_c_terzaghi_measured_porosity']:.4f}")
    print(f"  measured porosity       = {c['measured_porosity']:.4f}")
    print(f"  rel_err vs spec ref     = {c['rel_error_vs_spec_ref']*100:.2f}%  "
          f"(tol {REL_TOL*100:.0f}%)  -> {'PASS' if c['pass_vs_spec_ref'] else 'FAIL'}")
    print(f"  rel_err vs meas-porosity= {c['rel_error_vs_measured_porosity']*100:.2f}%")
    print(f"  wall_time               = {main_run['wall_time_s']:.1f} s")
    return 0 if c["pass_vs_spec_ref"] else 1


def _git_revision() -> str:
    import subprocess
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO,
            capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:  # pragma: no cover
        return "unknown"


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
