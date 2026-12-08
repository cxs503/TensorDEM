"""Compare both measured reactions with the symmetric static Hertz load.

Each row lists relative errors in bottom load, top load, and top-bottom balance,
in that order. All three use the prescribed static load as denominator.
"""
import argparse
import json
from pathlib import Path

import run as benchmark

def evaluate(substeps):
    if substeps <= 0:
        raise ValueError("substeps must be positive")
    config = benchmark.DEM3DConfig(
        nx=2, ny=2, nz=2, radius=benchmark.RADIUS, density=benchmark.DENSITY,
        contact_model="hertz", young_modulus=benchmark.YOUNG_MODULUS,
        poisson_ratio=benchmark.POISSON_RATIO, contact_damping=0.0,
        tool_radius=benchmark.TOOL_RADIUS, bottom_platen_enabled=True, platen_damping=0.0)
    rows = []
    for target, point in zip(benchmark.F_REF, benchmark.run_loading(substeps, config.recommended_dt), strict=True):
        bottom = point["F_wall_N"]
        top = point["tool_reaction_N"]
        errors = [abs(bottom-target)/target, abs(top-target)/target, abs(top-bottom)/target]
        rows.append(dict(target_N=target, bottom_N=bottom, top_N=top, errors=errors,
                         passed=all(error <= 0.02 for error in errors)))
    return dict(substeps=substeps, tolerance=0.02, rows=rows, passed=all(row["passed"] for row in rows))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("substeps", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = evaluate(args.substeps)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    raise SystemExit(0 if result["passed"] else 1)
