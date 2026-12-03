#!/usr/bin/env python3
"""Figure for BENCH-DEM-SHEAR-CAMPARELL-R1 (honest FAIL of the Bagnold leg).

Three panels:
1. tau vs gamma_dot (log-log): the measured flat line (n_raw=-0.03) vs the
   Bagnold n=2 reference slope.
2. tau* = tau/(rho d^2 gdot^2) vs kappa (log-log): the measured points collapse
   onto the elastic branch (tau* ~ kappa, beta=1, n=0) -- the opposite of the
   inertial branch the benchmark targets.
3. mean_overlap_ratio vs gamma_dot: every point sits above the linear-spring
   validity gate (0.12), i.e. the measurement is outside the contact-law band.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ART = REPO / "artifacts" / "DEM-SHEAR-CAMPBELL-R1"

d = json.loads((ART / "results.json").read_text())
pts = d["points"]
g = np.array([p["shear_rate"] for p in pts])
tau = np.array([p["tau"] for p in pts])
tstar = np.array([p["tau_star"] for p in pts])
kap = np.array([p["kappa"] for p in pts])
mov = np.array([p["mean_overlap_ratio"] for p in pts])

fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))

# --- panel 1: tau vs gdot ---------------------------------------------------
ax = axes[0]
ax.loglog(g, tau, "o-", color="C0", lw=1.6, label="measured (kn=1)")
# Bagnold n=2 reference line through the gdot=1 point
gref = np.array([1.0, 16.0])
ax.loglog(gref, tau[0] * (gref / 1.0) ** 2.0, "--", color="C3",
          label="Bagnold n=2 (ref)")
ax.set_xlabel("shear rate gdot")
ax.set_ylabel("shear stress tau")
ax.set_title("(a) tau vs gdot: measured n = "
             f"{d['n_raw']:.3f} (ref 2.0)")
ax.legend(fontsize=8)

# --- panel 2: tau* vs kappa -------------------------------------------------
ax = axes[1]
ax.loglog(kap, tstar, "o-", color="C0", lw=1.6, label="measured")
# elastic branch reference: tau* = A*kappa with A from the R3/R4 elastic
# coefficient (~0.0147 at the stiffest rung); draw the beta=1 guide
kref = np.array([kap.min(), kap.max()])
A_guide = 0.0147
ax.loglog(kref, A_guide * kref, ":", color="C2",
          label="elastic branch tau* ~ kappa (beta=1, n=0)")
ax.set_xlabel("stiffness number kappa = kn/(rho d^3 gdot^2)")
ax.set_ylabel("tau* = tau/(rho d^2 gdot^2)")
ax.set_title("(b) tau* vs kappa: elastic branch, not inertial")
ax.legend(fontsize=8)

# --- panel 3: mean overlap vs gdot ------------------------------------------
ax = axes[2]
ax.semilogx(g, mov, "o-", color="C0", lw=1.6, label="mean overlap/d")
ax.axhline(0.12, color="C3", ls="--", label="validity gate (0.12)")
ax.set_xlabel("shear rate gdot")
ax.set_ylabel("mean overlap ratio delta/d")
ax.set_title("(c) contact overlap: all points outside the\n"
             "linear-spring validity band")
ax.legend(fontsize=8)

fig.tight_layout()
out = ART / "dem_shear_campbell_r1.png"
fig.savefig(out, dpi=150)
print(f"wrote {out}")
