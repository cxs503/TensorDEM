#!/usr/bin/env python3
"""Generate benchmark figures from artifacts/results.json (zero hand-copy).

    PYTHONPATH=src python benchmarks/DEM-ICE-FLOE-ARCHIMEDES-DRAFT/make_figures.py
"""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "artifacts")

res = json.load(open(os.path.join(ART, "results.json")))
traj = res["trajectory"]
t = traj["t_s"]
draft = traj["draft_m"]
ref = res["ref"]
got = res["got"]

# ---------------------------------------------------------------- figure 1
fig, ax = plt.subplots(figsize=(8.0, 4.6), dpi=140)
ax.plot(t, draft, lw=1.2, color="tab:blue", label="DEM settled draft (RK4, 10000 steps)")
ax.axhline(ref["draft_analytic_m"], color="tab:red", ls="--", lw=1.4,
           label=f"Archimedes draft = {ref['draft_analytic_m']:.6f} m")
ax.axhline(ref["freeboard_analytic_m"], color="tab:green", ls=":", lw=1.4,
           label=f"freeboard = {ref['freeboard_analytic_m']:.6f} m (t - draft)")
ax.axhline(0.5, color="0.6", ls="-.", lw=1.0, label="release draft (centre at waterline)")
ax.set_xlabel("time [s]")
ax.set_ylabel("draft [m]")
ax.set_title("DEM-ICE-FLOE-ARCHIMEDES-DRAFT: settling to the Archimedes draft\n"
             f"rel. error draft = {res['rel_error']['draft_analytic']:.2e}, "
             f"freeboard = {res['rel_error']['freeboard_analytic']:.2e}")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(ART, "fig_settling.png"))
plt.close(fig)

# ---------------------------------------------------------------- figure 2
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 4.2), dpi=140)
conv = res["convergence_dt"]
dts = [c["dt_s"] for c in conv]
errs = [c["draft_rel_err"] for c in conv]
a1.semilogy(dts, errs, "o-", color="tab:blue", label="draft rel. error vs ref")
a1.axhline(0.05, color="tab:red", ls="--", lw=1.2, label="tolerance 5%")
a1.set_xlabel("dt [s]")
a1.set_ylabel("rel. error [-]")
a1.set_title("dt convergence (total time fixed 20 s)")
a1.legend(fontsize=8)
a1.grid(alpha=0.3, which="both")

sens = res["sensitivity_y0"]
y0s = [s["y0_m"] for s in sens]
se = [s["draft_rel_err"] for s in sens]
a2.semilogy(y0s, se, "s-", color="tab:green", label="draft rel. error vs ref")
a2.axhline(0.05, color="tab:red", ls="--", lw=1.2, label="tolerance 5%")
a2.set_xlabel("release height y0 [m]")
a2.set_ylabel("rel. error [-]")
a2.set_title("sensitivity to initial condition\n(equilibrium must be IC-independent)")
a2.legend(fontsize=8)
a2.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(os.path.join(ART, "fig_convergence.png"))
plt.close(fig)

print("figures written to", ART)
