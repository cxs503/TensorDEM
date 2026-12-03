#!/usr/bin/env python3
"""Generate the round-2 report figure for BENCH-DEM-SHEAR-CAMPBELL-R1 (m29795).

Two panels:
  (a) log-log tau vs gdot: the measured points (elastic regime, n~0) against the
      Bagnold n=2 reference scaling (tau ~ gdot^2).
  (b) kinetic stress share vs gdot: the stress is carried by the elastic
      contacts, not the particle kinetic energy (the inertial signature).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ART = REPO / "artifacts" / "DEM-SHEAR-CAMPBELL-R1"
OUT = HERE / "figure_r2.png"

res = json.loads((ART / "results.json").read_text())
pts = res["points"]
g = [p["shear_rate"] for p in pts]
tau = [p["tau"] for p in pts]
kin = [p["kinetic_stress_share"] for p in pts]
kappa = [p["kappa"] for p in pts]
meanov = [p["mean_overlap_ratio"] for p in pts]

n_raw = res["n_raw"]
REF_N = 2.0

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))

# --- (a) tau vs gdot (log-log) ---------------------------------------------
gg = np.logspace(np.log10(1.0), np.log10(16.0), 100)
# Bagnold reference: tau ~ gdot^2, normalised to pass through the gdot=1 point
tau_bagnold = tau[0] * (gg / g[0]) ** REF_N
# measured local slope (n_raw) for the "elastic" reference line
tau_elastic = tau[0] * (gg / g[0]) ** n_raw
ax1.loglog(gg, tau_bagnold, "k--", lw=1.5, label="Bagnold ref: n = 2 (tau ~ g$\\dot{}^2$)")
ax1.loglog(gg, tau_elastic, "g:", lw=1.5, label=f"measured slope: n = {n_raw:.3f} (elastic)")
ax1.loglog(g, tau, "o", ms=7, color="crimson", label="measured (phi=0.8, kn=1)")
ax1.set_xlabel("shear rate  $\\dot{\\gamma}$  (1/d)")
ax1.set_ylabel("shear stress  $\\tau$")
ax1.set_title("(a)  $\\tau$ vs $\\dot{\\gamma}$: elastic regime, not Bagnold")
ax1.legend(fontsize=8)
ax1.grid(True, which="both", alpha=0.3)
# annotate the kappa values
for gi, ki in zip(g, kappa):
    ax1.annotate(f"$\\kappa$={ki:.3g}", (gi, tau[list(gi and 0) if False else g.index(gi)]),
                 textcoords="offset points", xytext=(0, 8), fontsize=7, ha="center")

# --- (b) kinetic stress share vs gdot ---------------------------------------
ax2.semilogx(g, kin, "o-", ms=7, color="crimson", label="kinetic (collisional) share")
ax2.axhline(0.5, color="k", ls="--", lw=1, label="inertial threshold (share > 0.5)")
ax2.set_xlabel("shear rate  $\\dot{\\gamma}$  (1/d)")
ax2.set_ylabel("kinetic stress share  $|\\tau_{kin}|/(|\\tau_{kin}|+|\\tau_{con}|)$")
ax2.set_title("(b)  stress is contact-borne, not collision-borne")
ax2.legend(fontsize=8)
ax2.grid(True, which="both", alpha=0.3)
ax2.set_ylim(0, 1)

fig.suptitle("BENCH-DEM-SHEAR-CAMPBELL-R1 (m29795, R2): honest FAIL — "
             "elastic regime at fixed $\\phi$=0.8 (Campbell 2002: no rate path)",
             fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(OUT, dpi=140)
print("wrote", OUT)
