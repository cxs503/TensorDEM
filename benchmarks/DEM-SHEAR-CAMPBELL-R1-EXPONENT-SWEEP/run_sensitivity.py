#!/usr/bin/env python3
"""Sensitivity checks for DEM-SHEAR-CAMPBELL-R1-EXPONENT-SWEEP.

Produces sensitivity.json:
  * time-step sensitivity at gdot=1000 (dt/t_c = 0.02, 0.05, 0.10)
  * finite-size check N=400 at the same solid fraction (box side doubles to 40R)
  * steady-window check from the saved traces (transient vs steady mean)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as bench  # noqa: E402


def main():
    out = {"dt_sensitivity_gdot1000": [], "finite_size_gdot1000": None,
           "steady_window_check": {}}
    for dtf in (0.02, 0.05, 0.10):
        taus = []
        for k in (0,):
            p = bench.measure_point(1000.0, strain_total=5.0,
                                    strain_average_from=2.5, dt_factor=dtf,
                                    seed=bench.SEED + 104729 * k)
            taus.append(p["tau_2d_N_per_m"])
        out["dt_sensitivity_gdot1000"].append({
            "dt_factor": dtf,
            "tau_mean_N_per_m": float(np.mean(taus)),
            "tau_seeds_N_per_m": taus,
            "tau_star": bench.tau_star_of(float(np.mean(taus)), 1000.0),
        })
    p400 = bench.measure_point(1000.0, n_particles=400, solid_fraction=bench.PHI,
                               strain_total=2.5, strain_average_from=1.0,
                               dt_factor=0.05, seed=bench.SEED)
    out["finite_size_gdot1000"] = {
        "n_particles": 400,
        "box_lx_m": p400["lx"],
        "box_ly_m": p400["ly"],
        "solid_fraction": p400["solid_fraction"],
        "tau_2d_N_per_m": p400["tau_2d_N_per_m"],
        "tau_star": p400["tau_star"],
        "steady_drift_fine": p400["steady_drift_fine"],
        "max_overlap_ratio": p400["max_overlap_ratio"],
        "gates": p400["gates"],
    }
    # steady-window check from the saved single-seed traces (figures/trace_g*.json)
    for gd in (100.0, 1000.0):
        fp = HERE / "figures" / f"trace_g{int(gd)}.json"
        if not fp.exists():
            continue
        tr = json.loads(fp.read_text())
        s = np.asarray(tr["strain"])
        tau = np.asarray(tr["tau"])
        edges = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 3.5]
        blocks = []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (s >= a) & (s < b)
            if np.any(m):
                blocks.append({"strain_lo": a, "strain_hi": b,
                               "tau_mean_N_per_m": float(np.mean(tau[m]))})
        out["steady_window_check"][str(gd)] = blocks
    outp = HERE / "sensitivity.json"
    outp.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1)[:3000])


if __name__ == "__main__":
    main()
