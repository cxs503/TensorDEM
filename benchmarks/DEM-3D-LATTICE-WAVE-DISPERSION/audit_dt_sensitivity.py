#!/usr/bin/env python3
"""G4 dt-sensitivity: crest arrival time vs time step (m32066 audit).

Re-runs the solver pulse (same spec as run.py: 201x2x2, packet cell 100,
width 15 cells, amplitude 1e-6, first station at cell 120) with the base
auto dt, dt/2 and dt/4, and reports the crest arrival time at the first
station (trapezoid-integrated displacement, parabolic peak refinement --
identical measurement chain to run.py).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from tensordem.lattice_waves import PulseSpec, peak_time, pulse_experiment  # noqa: E402

R = 0.01
DENSITY = 917.0
K = 1000.0


def crest_arrival(dt: float | None, steps: int) -> dict:
    spec = PulseSpec(nx=201, ny=2, nz=2, packet_cell=100,
                    packet_width_cells=15.0, station_cells=(120, 140),
                    amplitude_m=1e-6)
    t0 = time.time()
    res = pulse_experiment(spec, bond_stiffness=K, radius=R, density=DENSITY,
                           contact_stiffness=1000.0, contact_damping=0.0,
                           steps=steps, dt=dt)
    times = res["times_s"]
    v = res["velocity_x_m_per_s"][0]
    u = [0.0]
    for i in range(1, len(times)):
        u.append(u[-1] + 0.5 * (v[i] + v[i - 1]) * (times[i] - times[i - 1]))
    t_arr = peak_time(times, u)
    return {
        "dt_s": res["spec"]["dt_s"],
        "steps": res["spec"]["steps"],
        "crest_arrival_s": t_arr,
        "measured_speed_m_per_s": 0.4 / t_arr,
        "runtime_s": time.time() - t0,
        "broken_bonds": res["broken_bonds"],
    }


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["base", "half", "quarter", "all"], default="all")
    args = ap.parse_args()
    base = half = quarter = None
    if args.mode in ("base", "all"):
        base = crest_arrival(None, 800)
    if args.mode in ("half", "all"):
        dt_base = base["dt_s"] if base else 4.038148602035792e-05
        half = crest_arrival(dt_base / 2.0, 1600)
    if args.mode in ("quarter", "all"):
        dt_base = base["dt_s"] if base else 4.038148602035792e-05
        quarter = crest_arrival(dt_base / 4.0, 3200)
    out = {k: v for k, v in {"base": base, "dt_over_2": half, "dt_over_4": quarter}.items() if v}
    if base and half:
        out["arrival_error_base_vs_half"] = abs(base["crest_arrival_s"] - half["crest_arrival_s"]) / half["crest_arrival_s"]
    if half and quarter:
        out["arrival_error_half_vs_quarter"] = abs(half["crest_arrival_s"] - quarter["crest_arrival_s"]) / quarter["crest_arrival_s"]
    out["predicted_arrival_s"] = 0.030185317496522146
    here = Path(__file__).resolve().parent
    with open(here / "audit_dt_sensitivity.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
