#!/usr/bin/env python3
"""Generate figures for the DEM-CHUTE-FLOW-BAGNOLD R3 report."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "results.json")) as f:
    r = json.load(f)

points = r["points"]
gated = [p for p in points if p["gates_all"]]

# --- Figure 1: log-log tau vs gamma_dot with Bagnold reference ---
fig, ax = plt.subplots(figsize=(7, 5))
g_all = [p["gamma_dot"] for p in points]
t_all = [p["tau"] for p in points]
g_gat = [p["gamma_dot"] for p in gated]
t_gat = [p["tau"] for p in gated]

ax.loglog(g_all, t_all, "o-", color="#888888", label="all points", zorder=2)
ax.loglog(g_gat, t_gat, "s", color="#d62728", markersize=10,
          label="gated points (fit)", zorder=3)

# Bagnold reference: tau ~ gdot^2 (n=2)
g_ref = np.array(g_all)
t_ref = t_gat[0] * (g_ref / g_gat[0]) ** 2.0
ax.loglog(g_ref, t_ref, "k--", label="Bagnold n=2 (ref)", zorder=1)

# Fit line
n_fit = r["exponent"]["n_bagnold"]
b_fit = r["exponent"]["log_amplitude"]
t_fit = np.exp(b_fit) * g_ref ** n_fit
ax.loglog(g_ref, t_fit, "r-", label=f"fit n={n_fit:.3f}", zorder=4)

ax.set_xlabel(r"$\dot{\gamma}$ (1/s)")
ax.set_ylabel(r"$\tau$ (DEM units)")
ax.set_title("Bagnold scaling: $\\tau$ vs $\\dot{\\gamma}$\n"
             f"(n={n_fit:.3f}, ref=2.0, rel_err={r['rel_error_n']:.1%})")
ax.legend(loc="upper left")
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig_scaling.png"), dpi=150)
plt.close(fig)

# --- Figure 2: regime diagnostics (kappa, kinetic share, overlap) ---
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
g = [p["gamma_dot"] for p in points]
kappa = [p["kappa"] for p in points]
kin = [p["kinetic_stress_share"] for p in points]
ov = [p["max_overlap_ratio"] for p in points]
gated_idx = [i for i, p in enumerate(points) if p["gates_all"]]

axes[0].loglog(g, kappa, "o-", color="#1f77b4")
axes[0].axhline(1.0, color="k", ls="--", alpha=0.5, label="kappa=1")
axes[0].axhline(1e4, color="r", ls="--", alpha=0.5, label="kappa=1e4")
for i in gated_idx:
    axes[0].axvline(g[i], color="g", alpha=0.3)
axes[0].set_xlabel(r"$\dot{\gamma}$ (1/s)")
axes[0].set_ylabel(r"$\kappa = k_n/(\rho d^3 \dot{\gamma}^2)$")
axes[0].set_title("Stiffness number")
axes[0].legend()
axes[0].grid(True, which="both", alpha=0.3)

axes[1].loglog(g, kin, "o-", color="#2ca02c")
axes[1].axhline(0.5, color="k", ls="--", alpha=0.5, label="kinetic_share=0.5")
for i in gated_idx:
    axes[1].axvline(g[i], color="g", alpha=0.3)
axes[1].set_xlabel(r"$\dot{\gamma}$ (1/s)")
axes[1].set_ylabel("kinetic stress share")
axes[1].set_title("Kinetic dominance")
axes[1].legend()
axes[1].grid(True, which="both", alpha=0.3)

axes[2].loglog(g, ov, "o-", color="#9467bd")
axes[2].axhline(0.05, color="k", ls="--", alpha=0.5, label="max_overlap=0.05")
for i in gated_idx:
    axes[2].axvline(g[i], color="g", alpha=0.3)
axes[2].set_xlabel(r"$\dot{\gamma}$ (1/s)")
axes[2].set_ylabel("max overlap / d")
axes[2].set_title("Overlap validity")
axes[2].legend()
axes[2].grid(True, which="both", alpha=0.3)

fig.suptitle("Regime diagnostics (green lines = gated points)", y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig_regime.png"), dpi=150,
            bbox_inches="tight")
plt.close(fig)

print("Figures saved:", os.path.join(HERE, "fig_scaling.png"),
      os.path.join(HERE, "fig_regime.png"))
