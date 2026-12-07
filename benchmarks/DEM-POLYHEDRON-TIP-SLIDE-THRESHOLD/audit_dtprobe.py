#!/usr/bin/env python3
"""m30649 probe: verify the m30527 dt_tipping claim.

Claim (case.json dt_tipping_rationale): the flat block_2x1 (a/h=2) is
numerically unstable at dt=5e-5 -- it tips spuriously ~15 deg below the
analytic arctan(a/h)=63.43 (48-52 deg), while it is stable at dt<=2e-5
(stable at 62.4, tips at 63.4).  The cube is unaffected.

This probe re-runs the exact G4 configuration (mu_tip=2.5, multi-point law,
t=0.2 s) for a grid of (shape, dt, theta) and reports tilt/slide.
Output: /tmp/audit_dtprobe.json
"""
from __future__ import annotations

import importlib.util
import json
import sys

sys.path.insert(0, "src")

spec = importlib.util.spec_from_file_location(
    "bench_run", "benchmarks/DEM-POLYHEDRON-TIP-SLIDE-THRESHOLD/run.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)

SHAPES = {"cube": {"name": "cube", "half_width_m": 0.005,
                   "half_height_m": 0.005},
          "block_2x1": {"name": "block_2x1", "half_width_m": 0.006,
                        "half_height_m": 0.003}}
MU_TIP = 2.5
T_TIP = 0.2
TOL = 3.0

rows = []
for sname, shape in SHAPES.items():
    for dt in (5.0e-5, 2.0e-5):
        for th in (48.0, 52.0, 62.0, 63.0, 64.0):
            system, particle, _ = bench.build_case(shape, MU_TIP, "multi",
                                                   False, 0, th)
            _, ds = bench.incline_basis(th)
            r = bench.run_case(system, particle, dt, T_TIP, ds)
            rows.append({"shape": sname, "dt": dt, "theta_deg": th,
                         "tilt_deg": r["tilt_deg"], "slide_m": r["slide_m"],
                         "tipped": bool(r["tilt_deg"] > TOL)})
            print(rows[-1], flush=True)

json.dump(rows, open("/tmp/audit_dtprobe.json", "w"), indent=2)
print("done")
