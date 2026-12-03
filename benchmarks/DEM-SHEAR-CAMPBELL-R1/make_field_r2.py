#!/usr/bin/env python3
"""Field snapshot for the round-2 report (m29795): particle positions coloured
by peculiar-velocity magnitude, with the contact network overlaid, at the end of
the gdot=16 run (the deepest 'inertial' point by kappa).  Shows the dense,
persistent-contact configuration that keeps the cell in the elastic regime.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensordem.elastic_limit_shear import (  # noqa: E402
    ElasticLimitShearCase, _neighbour_pairs, _min_image, simulate_plane_shear)

OUT = HERE / "field_snapshot_r2.png"

case = ElasticLimitShearCase(
    n_particles=400, solid_fraction=0.8, kn=1.0, shear_rate=16.0,
    strain_total=1.4, strain_average_from=0.7, dt_factor=0.004, seed=20261112)
out = simulate_plane_shear(case, verbose=False)
fs = out["final_state"]
x, y, vx, vy, s = fs["x"], fs["y"], fs["vx"], fs["vy"], fs["s"]
r = case.radii
lx, ly = case.lx, case.ly

# contact network at the final state
i, j, ddx, ddy = _neighbour_pairs(x, y, r, lx, ly, s, case.skin)
ddx, ddy = _min_image(x, y, i, j, lx, ly, s)
dist = np.sqrt(ddx * ddx + ddy * ddy)
dc = r[i] + r[j]
touch = dist < dc

speed = np.hypot(vx, vy)

fig, ax = plt.subplots(figsize=(6.4, 6.4))
sc = ax.scatter(x, y, c=speed, s=(2 * r * 40) ** 2, cmap="viridis",
                edgecolors="k", linewidths=0.3, alpha=0.9)
# draw a subset of contacts (to avoid clutter)
idx = np.where(touch)[0]
step = max(1, idx.size // 200)
for k in idx[::step]:
    ax.plot([x[i[k]], x[j[k]]], [y[i[k]], y[j[k]]], "w-", lw=0.4, alpha=0.5)
cb = fig.colorbar(sc, ax=ax)
cb.set_label("peculiar speed  $|\\mathbf{v}|$  (d/d$\\tau_c$)")
ax.set_xlim(0, lx)
ax.set_ylim(0, ly)
ax.set_aspect("equal")
ax.set_title(f"final state, $\\dot{{\\gamma}}$=16 (kappa={out['kappa']:.4g}): "
             f"dense persistent contacts, Z={out['coordination']:.2f}, "
             f"kinetic share={out['kinetic_stress_share']:.4f}")
ax.set_xlabel("x")
ax.set_ylabel("y")
fig.tight_layout()
fig.savefig(OUT, dpi=140)
print("wrote", OUT)
print(f"  Z={out['coordination']:.3f} kin_share={out['kinetic_stress_share']:.5f} "
      f"meanov={out['mean_overlap_ratio']:.4f} maxov={out['max_overlap_ratio']:.4f}")
