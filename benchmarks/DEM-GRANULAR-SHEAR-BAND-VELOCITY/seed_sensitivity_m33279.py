#!/usr/bin/env python3
"""m33279 independent-review: seed/initial-condition sensitivity probe.

Runs the reduced-config benchmark (n=600, 0.25 s total) with several seeds to
check that the shear-band velocity jump is robust to the initial lattice
jitter (not a fluke of seed=42).  The full case (n=1200, 0.7 s) is the
primary rerun; this probe is a secondary robustness check only.
"""
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from run import REF_VELOCITY_JUMP, TOLERANCE, run_shear_benchmark  # noqa: E402

seeds = [42, 43, 44, 45, 46]
rows = []
for s in seeds:
    r = run_shear_benchmark(None, n_particles=600, width=0.5,
                            t_settle=0.1, t_shear=0.15,
                            wall_overlap=0.0005, seed=s)
    jump = r["measured"]["velocity_jump_band"]
    rel = abs(jump - REF_VELOCITY_JUMP) / REF_VELOCITY_JUMP if jump else None
    rows.append({
        "seed": s,
        "velocity_jump_band": jump,
        "rel_error": rel,
        "passed": bool(rel is not None and rel <= TOLERANCE),
    })

out = {
    "probe": "seed_sensitivity (reduced config n=600, 0.25 s)",
    "ref": REF_VELOCITY_JUMP,
    "tolerance": TOLERANCE,
    "rows": rows,
    "summary": {
        "mean_jump": sum(x["velocity_jump_band"] for x in rows) / len(rows),
        "min_jump": min(x["velocity_jump_band"] for x in rows),
        "max_jump": max(x["velocity_jump_band"] for x in rows),
        "all_passed": all(x["passed"] for x in rows),
    },
}
out_path = os.path.join(_HERE, "..", "..", "artifacts",
                        "DEM-GRANULAR-SHEAR-BAND-VELOCITY-r2-m33279",
                        "seed_sensitivity.json")
os.makedirs(os.path.dirname(out_path), exist_ok=True)
with open(out_path, "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
print("saved:", out_path)
