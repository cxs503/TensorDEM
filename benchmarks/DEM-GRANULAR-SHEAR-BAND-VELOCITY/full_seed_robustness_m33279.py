#!/usr/bin/env python3
"""m33279 independent-review: FULL-config seed robustness probe.

The primary rerun (cj13262) used the documented seed=42 and reproduced the
m33278 PASS.  The reduced-config probe (cj13286) showed only seed=42 passes
(seeds 43-46 give 0.004-0.047 m/s jumps, rel.err 53-96%).  This probe runs
the FULL case (n=1200, 0.7 s705) with seeds 43/44/45 to check whether the
full-config result is robust to the initial lattice jitter or is a
seed=42-only artifact.
"""
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from run import REF_VELOCITY_JUMP, TOLERANCE, run_shear_benchmark  # noqa: E402

seeds = [43, 44, 45]
rows = []
for s in seeds:
    r = run_shear_benchmark(None, n_particles=1200, width=0.5,
                            t_settle=0.2, t_shear=0.5,
                            wall_overlap=0.0005, seed=s)
    jump = r["measured"]["velocity_jump_band"]
    rel = abs(jump - REF_VELOCITY_JUMP) / REF_VELOCITY_JUMP if jump else None
    rows.append({
        "seed": s,
        "velocity_jump_band": jump,
        "velocity_jump_full_range": r["measured"]["velocity_jump_full_range"],
        "v_top": r["measured"]["v_top"],
        "v_bottom": r["measured"]["v_bottom"],
        "bed_height_m": r["bed_height_m"],
        "area_fraction": r["area_fraction"],
        "rel_error": rel,
        "passed": bool(rel is not None and rel <= TOLERANCE),
    })

out = {
    "probe": "full_config_seed_robustness (n=1200, 0.7 s)",
    "ref": REF_VELOCITY_JUMP,
    "tolerance": TOLERANCE,
    "rows": rows,
    "summary": {
        "all_passed": all(x["passed"] for x in rows),
        "n_passed": sum(1 for x in rows if x["passed"]),
    },
}
out_path = os.path.join(_HERE, "..", "..", "artifacts",
                        "DEM-GRANULAR-SHEAR-BAND-VELOCITY-r2-m33279",
                        "full_seed_robustness.json")
os.makedirs(os.path.dirname(out_path), exist_ok=True)
with open(out_path, "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
print("saved:", out_path)
