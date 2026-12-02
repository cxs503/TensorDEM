#!/usr/bin/env python3
"""CASE-DEM-SILO-BEVERLOO benchmark entry point (m29520, rework round 3).

Runs a REAL 3-D DEM flat-bottom-orifice silo discharge (``tensordem.silo_discharge``
kernel via ``tensordem.beverloo_discharge.simulate_discharge``) and compares the
*measured* steady mass flow rate against the Beverloo (1961) correlation on a
**consistent density basis** (the correlation is evaluated at the *measured*
in-situ bed density, not a hard-coded packing fraction -- the m15418 audit
defect).  Writes machine-readable JSON + comparison figures under
``runs/m29520_beverloo/`` and prints a ref-vs-got summary.

Cases
-----
* ``d5``        -- the canonical m20055 D/d=5 case (silo_D/D=2.6, bed/D=4.0),
                   kn=1e6 (the m15259 stiffness that the m20585 diagnostic
                   identified as the converged value).  ~1500 particles, ~8 min.
* ``d5_kn1e5``  -- same geometry at kn=1e5 (the m20055 baseline, expected soft).
* ``d5_kn1e7``  -- same geometry at kn=1e7 (stiffer convergence check).
* ``min_ratio`` -- minimum validation-domain D/d=5 case (silo_D/D=2.5, bed/D=1.5),
                   ~500 particles, ~3 min.  Fast in-regime cross-check.
* ``smoke``     -- tiny 38-particle case, ~3 s.  Pipeline sanity only (NOT in the
                   Beverloo regime; do not use for the anchor verdict).

Usage
-----
    PYTHONPATH=src python scripts/run_beverloo_silo_benchmark.py --case d5
    PYTHONPATH=src python scripts/run_beverloo_silo_benchmark.py --case d5 --seed 20055
"""
from __future__ import annotations

import argparse
import json
import math
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tensordem.beverloo_discharge import BeverlooCase, simulate_discharge

REF_PATH = ROOT / "benchmarks" / "m20055_beverloo" / "ref_beverloo_1961.json"
OUT_DIR = ROOT / "runs" / "m29520_beverloo"

# Beverloo (1961) Eq. (4) p.265 coefficient pair for spherical particles.
C_LIT = 0.58
K_LIT = 1.4
TOL_PCT = 10.0  # feature_ledger CASE-DEM-SILO-BEVERLOO acceptance tolerance


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def _case(name: str, seed: int) -> BeverlooCase:
    """Build the named benchmark case (SI)."""
    if name == "smoke":
        return BeverlooCase(
            radius=0.01, density=2500.0, silo_radius=0.06, fill_height=0.06,
            orifice_diameter=0.06, packing_gap=0.0, jitter=0.002,
            settle_time=0.05, window=0.04, n_windows=5, max_time=0.25,
            packing="settled", plug_during_settle=True, settle_loose_gap=0.3,
            seed=seed)
    if name in ("d5", "d5_kn1e5", "d5_kn1e7"):
        kn = {"d5": 1.0e6, "d5_kn1e5": 1.0e5, "d5_kn1e7": 1.0e7}[name]
        return BeverlooCase(
            radius=0.010, density=2500.0, mu=0.30, mu_rolling=0.02,
            restitution=0.30, kn=kn, kt_ratio=0.5, gravity=9.81,
            silo_radius=0.130, fill_height=0.40, orifice_diameter=0.100,
            plate_thickness=0.010, wall_mu=0.0, packing_gap=0.0, jitter=0.05,
            seed=seed, max_time=3.6, settle_time=0.60, window=0.50, n_windows=5,
            packing="settled", plug_during_settle=True, settle_loose_gap=0.30,
            steady_quantiles=(0.20, 0.80))
    if name == "min_ratio":
        return BeverlooCase(
            radius=0.010, density=2500.0, mu=0.30, mu_rolling=0.02,
            restitution=0.30, kn=1.0e6, kt_ratio=0.5, gravity=9.81,
            silo_radius=0.125, fill_height=0.15, orifice_diameter=0.100,
            plate_thickness=0.010, wall_mu=0.0, packing_gap=0.0, jitter=0.05,
            seed=seed, max_time=3.6, settle_time=0.60, window=0.50, n_windows=5,
            packing="settled", plug_during_settle=True, settle_loose_gap=0.30,
            steady_quantiles=(0.20, 0.80))
    raise SystemExit(f"unknown case {name!r}")


def _in_beverloo_regime(case: BeverlooCase) -> dict:
    """Check the case against the ref validation_domain (D/d, silo_D/D, bed/D)."""
    d = case.diameter
    D = case.orifice_diameter
    silo_D = 2.0 * case.silo_radius
    return {
        "D_over_d": D / d,
        "silo_D_over_D": silo_D / D,
        "bed_height_over_D": case.fill_height / D,
        "D_over_d_min": 4.0,
        "silo_D_over_D_min": 2.5,
        "bed_height_over_D_min": 1.5,
        # small tolerance: 0.15/0.10 = 1.4999... in float64 must still count
        "in_regime": (D / d >= 4.0 - 1e-9) and (silo_D / D >= 2.5 - 1e-9)
                     and (case.fill_height / D >= 1.5 - 1e-9),
    }


def _figures(case: BeverlooCase, res: dict, regime: dict, fig_dir: Path) -> list[str]:
    """Write the discharge-curve and ref-vs-got comparison figures into fig_dir."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = fig_dir
    figs = []

    # 1. cumulative discharged mass vs time + steady window
    t = np.asarray(res.get("discharge_time_s", []), dtype=float)
    n = np.asarray(res.get("discharge_cumulative_n", []), dtype=float)
    mass = case.particle_mass
    if t.size:
        fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=110)
        ax.plot(t, n * mass, lw=1.6, color="tab:blue", label="cumulative discharged mass")
        iv = res.get("steady_interval_s", [0, 0])
        if iv[1] > iv[0]:
            ax.axvspan(iv[0], iv[1], color="tab:green", alpha=0.18,
                       label=f"steady window {iv[0]:.2f}-{iv[1]:.2f} s")
        ax.set_xlabel("time [s]")
        ax.set_ylabel("discharged mass [kg]")
        ax.set_title(f"{case.__class__.__name__} discharge  (n0={res['n_initial']})")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        p = out / "discharge_curve.png"
        fig.savefig(p)
        plt.close(fig)
        figs.append(str(p.relative_to(ROOT)))

    # 2. ref vs got (consistent basis) + recovered C
    W_got = res["steady_flow_rate_kg_s"]
    W_ref = res["beverloo_prediction"]["W_kg_s"]
    W_ref_leg = res["beverloo_prediction_legacy_phi064"]["W_kg_s"]
    C_rec = res["recovered_C"]
    C_rec_leg = res["recovered_C_legacy_phi064"]
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=110)
    labels = ["W_ref (consistent basis,\nmeasured bed density)",
              "W_got (DEM steady rate)",
              "W_ref (legacy phi=0.64)"]
    vals = [W_ref, W_got, W_ref_leg]
    cols = ["tab:blue", "tab:red", "tab:gray"]
    ax.bar(labels, vals, color=cols, width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("mass flow rate W [kg/s]")
    ax.set_title(f"Beverloo ref vs got  (C_rec={C_rec:.3f} consistent, "
                 f"{C_rec_leg:.3f} legacy)")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    p = out / "ref_vs_got.png"
    fig.savefig(p)
    plt.close(fig)
    figs.append(str(p.relative_to(ROOT)))
    return figs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", default="d5",
                    choices=["d5", "d5_kn1e5", "d5_kn1e7", "min_ratio", "smoke"])
    ap.add_argument("--seed", type=int, default=20055)
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    case_id = f"{args.case}_seed{args.seed}"

    case = _case(args.case, args.seed)
    regime = _in_beverloo_regime(case)
    ref = json.loads(REF_PATH.read_text()) if REF_PATH.exists() else {}

    t0 = time.time()
    res = simulate_discharge(case, C=C_LIT, k=K_LIT)
    wall = time.time() - t0

    W_got = float(res["steady_flow_rate_kg_s"])
    W_ref = float(res["beverloo_prediction"]["W_kg_s"])
    rel = float(res["rel_err_vs_beverloo"])
    rel_pct = rel * 100.0 if math.isfinite(rel) else None
    passed = (rel_pct is not None and abs(rel_pct) < TOL_PCT) and regime["in_regime"]

    figs = _figures(case, res, regime, out / case_id)

    record = {
        "case": "CASE-DEM-SILO-BEVERLOO",
        "case_id": case_id,
        "mission": "m29520",
        "git_sha": _git_sha(),
        "host": socket.gethostname(),
        "wall_clock_s": wall,
        "parameters": {
            "radius_m": case.radius, "density_kg_m3": case.density,
            "mu": case.mu, "mu_rolling": case.mu_rolling,
            "restitution": case.restitution, "kn_N_m": case.kn,
            "kt_ratio": case.kt_ratio, "gravity_m_s2": case.gravity,
            "silo_radius_m": case.silo_radius, "fill_height_m": case.fill_height,
            "orifice_diameter_m": case.orifice_diameter,
            "plate_thickness_m": case.resolved_plate_thickness,
            "wall_mu": case.wall_mu, "packing": case.packing,
            "plug_during_settle": case.plug_during_settle,
            "settle_loose_gap": case.settle_loose_gap,
            "settle_time_s": case.settle_time, "window_s": case.window,
            "n_windows": case.n_windows, "seed": case.seed,
            "dt_s": float(res["dt"]), "steps": int(res["steps"]),
        },
        "regime": regime,
        "n_initial": res["n_initial"],
        "n_discharged": res["n_discharged"],
        "bulk_density_bed_kg_m3": res["bulk_density_bed_kg_m3"],
        "packing_fraction_bed": res["packing_fraction_bed"],
        "steady_rate_cv": res["steady_rate_cv"],
        "W_got_kg_s": W_got,
        "W_ref_kg_s": W_ref,
        "W_ref_basis": res["beverloo_prediction"]["rho_b_basis"],
        "rel_err": rel,
        "rel_err_pct": rel_pct,
        "C_recovered": res["recovered_C"],
        "C_recovered_legacy_phi064": res["recovered_C_legacy_phi064"],
        "rel_err_legacy_phi064_pct":
            res["rel_err_vs_beverloo_legacy_phi064"] * 100.0
            if math.isfinite(res["rel_err_vs_beverloo_legacy_phi064"]) else None,
        "tolerance_pct": TOL_PCT,
        "passed": bool(passed),
        "verdict": ("PASS" if passed else
                    ("FAIL" if regime["in_regime"] else "OUT_OF_REGIME")),
        "reference": ref.get("source", {}),
        "C_lit": C_LIT, "k_lit": K_LIT,
        "figures": figs,
        "result": res,
    }
    jpath = out / f"{record['case_id']}.json"
    jpath.write_text(json.dumps(record, indent=2, default=float))

    print("=" * 68)
    print(f"CASE-DEM-SILO-BEVERLOO  [{record['case_id']}]")
    print(f"  regime: D/d={regime['D_over_d']:.2f}  silo_D/D={regime['silo_D_over_D']:.2f}"
          f"  bed/D={regime['bed_height_over_D']:.2f}  in_regime={regime['in_regime']}")
    print(f"  n0={record['n_initial']}  n_discharged={record['n_discharged']}"
          f"  steps={record['parameters']['steps']}  wall={wall:.1f}s")
    print(f"  rho_b_bed={record['bulk_density_bed_kg_m3']:.1f} kg/m3"
          f"  phi_bed={record['packing_fraction_bed']:.3f}")
    print(f"  W_got ={W_got:.4f} kg/s   W_ref={W_ref:.4f} kg/s ({record['W_ref_basis']})")
    print(f"  rel_err={rel_pct:+.2f}%   C_recovered={record['C_recovered']:.4f}"
          f"   (legacy phi0.64: {record['rel_err_legacy_phi064_pct']:+.2f}%)")
    print(f"  tolerance=<{TOL_PCT}%  ->  {record['verdict']}")
    print(f"  json: {jpath}")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
