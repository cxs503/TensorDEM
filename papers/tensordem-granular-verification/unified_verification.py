#!/usr/bin/env python3
"""Unified granular verification: Haff cooling, Bagnold shear, mu(I) rheology.

Generates a unified verification table with >=3 particle-number levels per
benchmark.  All numbers are read from solver output (zero hand-copying).

Reference anchors:
  Haff 1983 JFM 132:401  (cooling exponent = -2)
  Silbert et al. 2001 PRE 64:051302 (Bagnold exponent p = 1.5)
  GDR MiDi 2004 JFM 504:275 / Jop et al. 2006 Nature 441:727 (mu_s ~ 0.38)
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

# Add src to path
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

# ---------------------------------------------------------------------------
# 1. Haff cooling law
# ---------------------------------------------------------------------------
from tensordem.granular_gas import (
    GasConfig,
    simulate_cooling,
    fit_haff_law,
    theory_cooling_coefficient,
)

HAFF_REF_EXPONENT = -2.0
HAFF_REF_K_SOURCE = "Haff (1983) JFM 132:401; Jenkins & Savage (1983) JFM 130:187"

def run_haff(n_particles: int) -> dict:
    """Run Haff cooling for a given particle count."""
    cfg = GasConfig(
        dim=2,
        n_particles=n_particles,
        packing=0.05,
        restitution=0.90,
        kn=200.0,
        dt_per_contact=20.0,
        theta0=1.0,
        steps=5000,
        sample_every=200,
        stop_ratio=50.0,
        skin=0.25,
        rebuild=10,
        seed=20261112,
        record_velocity=True,
    )
    run = simulate_cooling(cfg)
    fit = run.fit
    theory_K = theory_cooling_coefficient(cfg.dim, cfg.number_density, cfg.restitution)
    
    # Compute exponent from fit parameters
    start_frac = 0.10
    end_frac = 0.95
    lo = int(start_frac * len(run.times))
    hi = max(lo + 5, int(end_frac * len(run.times)))
    tt = run.times[lo:hi]
    yy = run.theta[lo:hi] ** -0.5
    slope, intercept = np.polyfit(tt, yy, 1)
    t_end = tt[-1]
    exp_from_fit = -2.0 * slope * t_end / (intercept + slope * t_end)
    
    return {
        "benchmark": "Haff Cooling",
        "n_particles": n_particles,
        "exponent_loglog": fit["exponent"],
        "exponent_fit_params": round(exp_from_fit, 4),
        "r2": fit["r2"],
        "K_meas": fit["K_meas"],
        "K_theory": round(theory_K, 6),
        "K_ratio": round(fit["K_meas"] / theory_K, 4) if theory_K else None,
        "cooling_ratio": float(run.theta0_measured / run.theta[-1]) if len(run.theta) > 0 and run.theta[-1] > 0 else None,
        "steps_run": len(run.times),
        "max_overlap": run.max_overlap,
        "total_impacts": int(run.impacts[-1]) if len(run.impacts) > 0 else 0,
        "reference": {
            "quantity": "cooling_exponent",
            "value": HAFF_REF_EXPONENT,
            "source": HAFF_REF_K_SOURCE,
        },
    }

# ---------------------------------------------------------------------------
# 2. Bagnold shear (chute flow)
# ---------------------------------------------------------------------------
from tensordem.inclined_plane import (
    InclinedPlaneCase,
    simulate_chute,
    fit_bagnold_exponent,
)

BAGNOLD_REF_P = 1.5
BAGNOLD_REF_SOURCE = "Silbert et al. (2001) PRE 64:051302, Sec. IV"

def run_bagnold(n_particles: int) -> dict:
    """Run Bagnold chute flow for a given particle count."""
    # Adjust height to get roughly the target n_particles
    # n_mobile = height * lx * lz (in d^2 units)
    # lx=16, lz=8 -> area = 128 d^2
    # height = n_particles / 128
    height = n_particles / 128.0
    
    case = InclinedPlaneCase(
        theta_deg=24.0,
        height=height,
        lx=16.0,
        lz=8.0,
        packing_gap=0.04,
        packing_jitter=0.03,
        seed=20010513,
        radius=0.5,
        density=1.909859317102744,
        kn=2.0e4,
        kt_ratio=2.0 / 7.0,
        mu=0.50,
        mu_rolling=0.0,
        restitution=0.88,
        gravity=1.0,
        base_layers=1,
        base_gap=0.06,
        skin=0.35,
        pair_refresh=8,
    )
    
    t_end = 5.0
    steady_frac = 0.4
    sample_every = 40
    
    res = simulate_chute(case, t_end=t_end, steady_frac=steady_frac,
                         sample_every=sample_every, verbose=False)
    
    # Extract Bagnold exponent
    p_fit = res.get("fits", {}).get("p", float("nan"))
    r2_fit = res.get("fits", {}).get("r2", float("nan"))
    
    # Extract bulk metrics
    metrics = res.get("metrics", {})
    vx_mean = metrics.get("vx_mean_steady", float("nan"))
    vx_max = metrics.get("vx_max_steady", float("nan"))
    ke_steady = metrics.get("ke_steady", float("nan"))
    flowing = metrics.get("flowing", False)
    
    return {
        "benchmark": "Bagnold Shear",
        "n_particles": n_particles,
        "bagnold_p": round(p_fit, 4) if not math.isnan(p_fit) else None,
        "bagnold_r2": round(r2_fit, 4) if not math.isnan(r2_fit) else None,
        "vx_mean_over_vref": round(vx_mean, 4) if not math.isnan(vx_mean) else None,
        "vx_max_over_vref": round(vx_max, 4) if not math.isnan(vx_max) else None,
        "ke_steady": round(ke_steady, 6) if not math.isnan(ke_steady) else None,
        "flowing": flowing,
        "height_d": round(height, 2),
        "reference": {
            "quantity": "bagnold_exponent_p",
            "value": BAGNOLD_REF_P,
            "source": BAGNOLD_REF_SOURCE,
        },
    }

# ---------------------------------------------------------------------------
# 3. mu(I) direct shear
# ---------------------------------------------------------------------------
from tensordem.mu_i_rheology import MuICase, simulate_shear

MU_I_REF_MU_S = 0.38
MU_I_REF_SOURCE = "GDR MiDi (2004) JFM 504:275; Jop et al. (2006) Nature 441:727"

def run_mu_i(n_particles: int) -> dict:
    """Run mu(I) direct shear for a given particle count."""
    r = 0.005
    density = 2500.0
    mu = 0.5
    restitution = 0.3
    kn = 1.0e5
    shear_rate = 5.0
    normal_stress = 5000.0
    
    # Target packing fraction ~0.6
    # V = box_width * box_depth * fill_height
    # n = phi * V / (4/3 pi r^3)
    # Let's fix box_width=0.06, box_depth=0.03, and adjust fill_height
    # V = 0.06 * 0.03 * h = 0.0018 * h
    # n = 0.6 * 0.0018 * h / (4/3 pi 0.005^3) = 0.6 * 0.0018 * h / (5.236e-7) = 2063 * h
    # So h = n / 2063
    fill_height = n_particles / 2063.0
    
    case = MuICase(
        radius=r,
        density=density,
        mu=mu,
        mu_rolling=0.05,
        restitution=restitution,
        kn=kn,
        kt_ratio=0.5,
        box_width=0.06,
        box_depth=0.03,
        fill_height=fill_height,
        shear_rate=shear_rate,
        normal_stress=normal_stress,
        packing_gap=0.02,
        jitter=0.01,
        seed=5279,
        max_time=0.1,
        sample_interval=50,
    )
    
    res = simulate_shear(case, return_history=True)
    
    # Extract mu(I) rheology data
    mu_eff = res.get("mu_eff", float("nan"))
    I = res.get("I", float("nan"))
    tau = res.get("tau", float("nan"))
    P = res.get("P", float("nan"))
    gamma_dot = res.get("gamma_dot", float("nan"))
    
    return {
        "benchmark": "mu(I) Direct Shear",
        "n_particles": n_particles,
        "mu_eff": round(mu_eff, 4) if not math.isnan(mu_eff) else None,
        "I": round(I, 4) if not math.isnan(I) else None,
        "tau": round(tau, 4) if not math.isnan(tau) else None,
        "P": round(P, 4) if not math.isnan(P) else None,
        "gamma_dot": round(gamma_dot, 4) if not math.isnan(gamma_dot) else None,
        "mu_s_measured": round(mu_eff, 4) if not math.isnan(mu_eff) else None,
        "reference": {
            "quantity": "mu_s (static friction)",
            "value": MU_I_REF_MU_S,
            "source": MU_I_REF_SOURCE,
        },
    }

# ---------------------------------------------------------------------------
# Main: run all benchmarks and generate unified table
# ---------------------------------------------------------------------------
def main():
    out_dir = HERE / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    n_levels = [20, 50, 100]
    
    all_results = []
    
    print("=== Running Haff Cooling ===", flush=True)
    for n in n_levels:
        print(f"  n={n} ...", flush=True)
        t0 = time.perf_counter()
        r = run_haff(n)
        wall = time.perf_counter() - t0
        print(f"    exponent_fit={r['exponent_fit_params']:.4f}, R2={r['r2']:.6f}, wall={wall:.1f}s", flush=True)
        all_results.append(r)
    
    print("\n=== Running Bagnold Shear ===", flush=True)
    for n in n_levels:
        print(f"  n={n} ...", flush=True)
        t0 = time.perf_counter()
        r = run_bagnold(n)
        wall = time.perf_counter() - t0
        print(f"    p={r['bagnold_p']}, R2={r['bagnold_r2']}, wall={wall:.1f}s", flush=True)
        all_results.append(r)
    
    print("\n=== Running mu(I) Direct Shear ===", flush=True)
    for n in n_levels:
        print(f"  n={n} ...", flush=True)
        t0 = time.perf_counter()
        r = run_mu_i(n)
        wall = time.perf_counter() - t0
        print(f"    mu_eff={r['mu_eff']}, I={r['I']}, wall={wall:.1f}s", flush=True)
        all_results.append(r)
    
    # Build unified table
    unified = {
        "title": "TensorDEM Granular Verification: Haff / Bagnold / mu(I)",
        "mission_id": "m30390",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "reference_anchors": {
            "Haff Cooling": {
                "quantity": "cooling_exponent",
                "value": HAFF_REF_EXPONENT,
                "source": HAFF_REF_K_SOURCE,
                "tolerance_rel": 0.05,
            },
            "Bagnold Shear": {
                "quantity": "bagnold_exponent_p",
                "value": BAGNOLD_REF_P,
                "source": BAGNOLD_REF_SOURCE,
                "tolerance_rel": 0.15,
            },
            "mu(I) Direct Shear": {
                "quantity": "mu_s (static friction)",
                "value": MU_I_REF_MU_S,
                "source": MU_I_REF_SOURCE,
                "tolerance_rel": 0.10,
            },
        },
        "results": all_results,
        "summary": {
            "n_benchmarks": 3,
            "n_levels_per_benchmark": len(n_levels),
            "total_runs": len(all_results),
            "run_script": str(Path(__file__).relative_to(REPO)),
        },
    }
    
    out_path = out_dir / "unified_table.json"
    out_path.write_text(json.dumps(unified, indent=2, default=str))
    print(f"\nWrote {out_path}")
    
    # Also write a simple run.py for reproducibility
    run_py = HERE / "run.py"
    run_py.write_text(f'''#!/usr/bin/env python3
"""Reproducible run for m30390 unified granular verification."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from pathlib import Path
HERE = Path(__file__).resolve().parent
exec(open(HERE / "unified_verification.py").read())
if __name__ == "__main__":
    main()
''')
    run_py.chmod(0o755)
    
    return unified

if __name__ == "__main__":
    main()
