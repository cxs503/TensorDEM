#!/usr/bin/env python3
"""Report figures for mission 35615 (R3 re-verification).

All data injected from artifacts/.../results.json -- zero hand-copy.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
ART = os.path.join(ROOT, "artifacts", "DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP")
res = json.load(open(os.path.join(ART, "results.json")))

ratios = [0.7, 0.8, 0.9, 0.95]
ref = [1.0 - r for r in ratios]
disc = [res["got"][f"ratio_{r}"]["freeboard_fraction_discrete"] for r in ratios]
cont = [res["got"][f"ratio_{r}"]["freeboard_fraction_continuum"] for r in ratios]
prod = [res["got"][f"ratio_{r}"]["freeboard_fraction_production"] for r in ratios]
err_d = [res["rel_error"][f"ratio_{r}"]["discrete"] for r in ratios]

# ---- Fig 1: freeboard fraction vs density ratio -----------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
ax1.plot(ratios, ref, "k-", lw=1.5, label="Archimedes ref  f = 1 - ratio")
ax1.plot(ratios, disc, "o-", color="tab:blue", ms=7,
         label="DEM per-particle cell device (GATE)")
ax1.plot(ratios, cont, "s--", color="tab:green", ms=6,
         label="continuum closed form (cross-check)")
ax1.plot(ratios, prod, "^:", color="tab:red", ms=6,
         label="production time-integrated (cross-check)")
for x, y, e in zip(ratios, disc, err_d):
    ax1.annotate(f"{e:.1e}", (x, y), textcoords="offset points",
                 xytext=(0, 9), ha="center", fontsize=8, color="tab:blue")
ax1.set_xlabel("density ratio  rho_ice / rho_water")
ax1.set_ylabel("freeboard fraction  f / t")
ax1.set_title("Settled freeboard vs density ratio (R=1 m, t=0.2 m, n=500)")
ax1.legend(fontsize=8)
ax1.grid(alpha=0.3)

ax2.semilogy(ratios, err_d, "o-", color="tab:blue",
             label="cell device (GATE)")
ax2.axhline(0.05, color="r", ls="--", lw=1.2, label="rel_tol = 5%")
ax2.set_xlabel("density ratio  rho_ice / rho_water")
ax2.set_ylabel("rel. error vs Archimedes ref")
ax2.set_title("Gate: per-particle device error (all 4 ratios << 5%)")
ax2.legend(fontsize=8)
ax2.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(os.path.join(ART, "fig_freeboard_vs_ratio.png"), dpi=100)
print("fig1 ok")

# ---- Fig 2: convergence at ratio 0.9 ----------------------------------
conv = res["convergence_ratio_0.9"]
fig, ax = plt.subplots(figsize=(7.2, 4.4))
for model, color, mk in (("cell", "tab:blue", "o"),
                          ("sphere_cap", "tab:red", "s")):
    ns = [row["n_requested"] for row in conv[model]]
    errs = [row["rel_error"] for row in conv[model]]
    ax.loglog(ns, errs, mk + "-", color=color, ms=7,
              label=f"{model} device")
    for n, e, row in zip(ns, errs, conv[model]):
        ax.annotate(f"N={row['n_particles']}", (n, e),
                    textcoords="offset points", xytext=(6, 4),
                    fontsize=7, color=color)
ax.axhline(0.05, color="k", ls="--", lw=1.2, label="rel_tol = 5%")
ax.set_xlabel("requested particle count n")
ax.set_ylabel("freeboard rel. error (ratio 0.9)")
ax.set_title("Device comparison at ratio 0.9: cell (finite-volume) vs "
             "legacy sphere-cap")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(os.path.join(ART, "fig_convergence.png"), dpi=100)
print("fig2 ok")
