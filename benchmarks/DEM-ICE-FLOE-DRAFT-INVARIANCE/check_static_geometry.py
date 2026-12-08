"""Independent quadrature of submerged disk areas for the prescribed particle poses."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

import run

NODES, WEIGHTS = np.polynomial.legendre.leggauss(16)

def displaced_fraction(height, offsets):
    # Integrate horizontal chords, with y = R sin(theta), from disk bottom to waterline.
    radius = run.PARTICLE_RADIUS
    upper = np.arcsin(np.clip(-(height + offsets) / radius, -1, 1))
    half_span = (upper + math.pi / 2) / 2
    angles = -math.pi / 2 + half_span[:, None] * (1 + NODES)
    areas = 2 * radius**2 * half_span * ((np.cos(angles)**2) @ WEIGHTS)
    return float(np.mean(areas) / (math.pi * radius**2))

def check(records):
    shapes = {"hex_lattice": run.get_hex_lattice(), "slab_lattice": run.get_slab_lattice(),
              "irregular_convex_hull": run.get_irregular_convex_hull()}
    rows = []
    for shape, points in shapes.items():
        for angle in (0, 15, 30, 45):
            key = f"{shape}_o{angle}"
            result = records[key]
            a = math.radians(angle)
            offsets = points.numpy() @ [math.sin(a), math.cos(a)]
            lo = -max(offsets) - run.PARTICLE_RADIUS
            hi = -min(offsets) + run.PARTICLE_RADIUS
            for _ in range(55):
                mid = (lo + hi) / 2
                if displaced_fraction(mid, offsets) > 0.9:
                    lo = mid
                else:
                    hi = mid
            eq = (lo + hi) / 2
            ref = run.PARTICLE_RADIUS - min(offsets) - eq
            error = abs(result["draft_m"] / ref - 1)
            rows.append(dict(pose=key, settled=result["converged"], steps=result["n_steps"],
                             displacement_fraction=displaced_fraction(result["y_settled"], offsets),
                             measured_draft_m=result["draft_m"], reference_draft_m=ref,
                             relative_draft_error=error,
                             passed=bool(result["converged"] and error <= 0.05)))
    return rows

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = check(json.loads(args.source.read_text())["static_results"])
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    raise SystemExit(0 if all(r["passed"] for r in rows) else 1)
