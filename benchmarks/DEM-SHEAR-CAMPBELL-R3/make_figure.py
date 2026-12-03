#!/usr/bin/env python3
"""Generate the R3 benchmark figure: tau* vs kappa (log-log) with iso-kappa
groups, the global fit tau* ~ kappa^beta, and the elastic/inertial reference
slopes. Reads artifacts/DEM-SHEAR-CAMPBELL-R3/results.json (zero hand-copy)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
res = json.loads((REPO / "artifacts" / "DEM-SHEAR-CAMPBELL-R3" / "results.json").read_text())

pts = [p for p in res["points"] if p["gates"]["all"]]
k = np.array([p["kappa"] for p in pts])
ts = np.array([p["tau_star"] for p in pts])
beta = res["global_fit"]["beta"]

# group colours
groups = {}
for p in pts:
    groups.setdefault(p["group"] or p["tag"], p)
gkeys = list(groups)
cmap = plt.get_cmap("tab10")

fig, ax = plt.subplots(figsize=(7.2, 5.6), dpi=150)
for i, gk in enumerate(gkeys):
    sub = [p for p in pts if (p["group"] or p["tag"]) == gk]
    kk = [p["kappa"] for p in sub]
    tt = [p["tau_star"] for p in sub]
    lbl = gk if len(sub) > 1 else None
    ax.scatter(kk, tt, s=90, color=cmap(i % 10), edgecolor="k", zorder=3,
               label=lbl if lbl else None)
    for p in sub:
        ax.annotate(f"{p['tag']}", (p["kappa"], p["tau_star"]),
                    textcoords="offset points", xytext=(6, 5), fontsize=6.5)

# fit line
kfit = np.logspace(np.log10(k.min()), np.log10(k.max()), 100)
tfit = ts.mean() * (kfit / k.mean()) ** beta
ax.plot(kfit, tfit, "k-", lw=1.6,
        label=f"fit  $\\tau^*\\propto\\kappa^{{\\beta}}$,  $\\beta$={beta:.3f}")
# reference slopes (elastic beta=1, inertial beta=0) through the data centroid
kc, tc = k.mean(), ts.mean()
ax.plot(kfit, tc * (kfit / kc) ** 1.0, "g--", lw=1.2,
        label="elastic limit  $\\beta$=1  ($n$=0)")
ax.plot(kfit, np.full_like(kfit, tc), "r--", lw=1.2,
        label="inertial limit  $\\beta$=0  ($n$=2)")

ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel(r"$\kappa = k_n/(\rho d^3 \dot\gamma^2)$")
ax.set_ylabel(r"$\tau^* = \tau/(\rho d^2 \dot\gamma^2)$")
ax.set_title("DEM-SHEAR-CAMPBELL-R3: kappa-collapse of $\\tau^*$\n"
             f"iso-kappa groups (same colour) collapse;  $\\beta$={beta:.3f}, "
             f"$n$=2(1-$\\beta$)={2*(1-beta):.3f},  $R^2$={res['global_fit']['r2']:.3f}")
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=7, loc="lower right")
fig.tight_layout()
out = HERE / "fig_kappa_collapse.png"
fig.savefig(out)
print("saved", out)
