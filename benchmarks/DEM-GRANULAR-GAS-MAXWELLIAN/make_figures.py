#!/usr/bin/env python3
"""Figures for BENCH-DEM-GRANULAR-GAS-MAXWELLIAN (all data from results.json)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RES = json.loads((REPO / "artifacts" / "DEM-GRANULAR-GAS-MAXWELLIAN" / "results.json").read_text())
OUT = REPO / "artifacts" / "DEM-GRANULAR-GAS-MAXWELLIAN"
OUT.mkdir(parents=True, exist_ok=True)

dec_n = RES["tolerance"]["decision_n"]
dec = next(r for r in RES["ladder"] if r["n_particles"] == dec_n)
vel = np.array(dec["vel_final"])
speed = np.array(dec["speed_final"])
theta = dec["theta_final"]
sigma = math.sqrt(theta)
ref_ratio = RES["ref"]["mean_speed_ratio"]

# ---------------------------------------------------------------- fig 1
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
vx = vel[:, 0]
bins = np.linspace(vx.min(), vx.max(), 60)
ax[0].hist(vx, bins=bins, density=True, alpha=0.55, color="tab:blue", label="DEM final state (n=2500)")
x = np.linspace(vx.min(), vx.max(), 400)
ax[0].plot(x, np.exp(-x**2 / (2 * sigma**2)) / (sigma * math.sqrt(2 * math.pi)),
           "r-", lw=2, label=f"Gaussian PDF, $\\sigma^2=\\theta_f$={theta:.4f}")
ax[0].set_xlabel("$v_x$ (dimensionless)")
ax[0].set_ylabel("PDF")
ax[0].set_title("Per-component velocity: Gaussian (kurtosis check)")
ax[0].legend(fontsize=8)

q = np.sort(vx)
n = q.size
pp = (np.arange(1, n + 1) - 0.5) / n
from scipy.stats import norm  # noqa: E402
ax[1].plot(norm.ppf(pp), q, "o", ms=2.5, alpha=0.6, label="DEM $v_x$ quantiles")
lim = [min(q.min(), norm.ppf(pp[0]) * sigma), max(q.max(), norm.ppf(pp[-1]) * sigma)]
ax[1].plot(lim, [l * sigma for l in lim], "r-", lw=2, label="Gaussian reference")
ax[1].set_xlabel("Gaussian quantile")
ax[1].set_ylabel("DEM quantile")
ax[1].set_title("Q-Q plot (linearity = Gaussianity)")
ax[1].legend(fontsize=8)
fig.suptitle(f"DEM-GRANULAR-GAS-MAXWELLIAN: excess kurtosis = {dec['excess_kurtosis']:+.4f} (ref 0, tol 0.15)",
             fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "fig1_velocity_gaussian.png", dpi=140)
plt.close(fig)

# ---------------------------------------------------------------- fig 2
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
bins = np.linspace(0, speed.max() * 1.05, 70)
ax[0].hist(speed, bins=bins, density=True, alpha=0.55, color="tab:blue",
           label="DEM final speeds (n=2500)")
s = np.linspace(0, speed.max() * 1.05, 400)
ray = s / sigma**2 * np.exp(-s**2 / (2 * sigma**2))
ax[0].plot(s, ray, "r-", lw=2, label="Rayleigh PDF $s\\,e^{-s^2/2\\theta_f}/\\theta_f$")
ax[0].set_xlabel("|v| (dimensionless)")
ax[0].set_ylabel("PDF")
ax[0].set_title("Speed distribution: Rayleigh (mean-speed-ratio check)")
ax[0].legend(fontsize=8)

got_ratio = dec["mean_speed_ratio"]
ax[1].bar(["ref\nsqrt(pi/2)", "DEM\nn=2500"], [ref_ratio, got_ratio],
          color=["tab:gray", "tab:blue"], width=0.5)
ax[1].axhline(ref_ratio, color="r", ls="--", lw=1)
ax[1].text(0.02, ref_ratio + 0.002, f"ref = {ref_ratio:.4f}", fontsize=8, color="r")
ax[1].set_ylabel("mean speed / sqrt(theta)")
ax[1].set_title(f"rel. error = {dec['rel_error_ratio']:.4f} (tol 0.05)")
ax[1].set_ylim(1.2, 1.31)
fig.suptitle("DEM-GRANULAR-GAS-MAXWELLIAN: 2-D Maxwellian speed distribution", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "fig2_speed_rayleigh.png", dpi=140)
plt.close(fig)

# ---------------------------------------------------------------- fig 3
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ns = [r["n_particles"] for r in RES["ladder"]]
ratios = [r["mean_speed_ratio"] for r in RES["ladder"]]
kurts = [r["excess_kurtosis"] for r in RES["ladder"]]

ax[0].plot(ns, ratios, "o-", color="tab:blue", label="DEM")
ax[0].axhline(ref_ratio, color="r", ls="--", lw=1.5, label=f"ref = {ref_ratio:.4f}")
ax[0].fill_between(ns, ref_ratio * 0.95, ref_ratio * 1.05, color="r", alpha=0.12, label="5% band")
for n_, r_ in zip(ns, ratios):
    ax[0].annotate(f"{r_:.4f}", (n_, r_), textcoords="offset points", xytext=(0, 8),
                   ha="center", fontsize=8)
ax[0].set_xscale("log")
ax[0].set_xticks(ns)
ax[0].set_xlabel("n_particles (log)")
ax[0].set_ylabel("mean speed / sqrt(theta)")
ax[0].set_title("Convergence of mean-speed ratio")
ax[0].legend(fontsize=8)

ax[1].plot(ns, kurts, "s-", color="tab:blue", label="DEM")
ax[1].axhline(0.0, color="r", ls="--", lw=1.5, label="ref = 0")
ax[1].fill_between(ns, -0.15, 0.15, color="r", alpha=0.12, label="abs 0.15 band")
for n_, k_ in zip(ns, kurts):
    ax[1].annotate(f"{k_:+.3f}", (n_, k_), textcoords="offset points", xytext=(0, 8),
                   ha="center", fontsize=8)
ax[1].set_xscale("log")
ax[1].set_xticks(ns)
ax[1].set_xlabel("n_particles (log)")
ax[1].set_ylabel("excess kurtosis")
ax[1].set_title("Convergence of excess kurtosis")
ax[1].legend(fontsize=8)
fig.suptitle(f"DEM-GRANULAR-GAS-MAXWELLIAN: N-ladder convergence (decision at n={dec_n})", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "fig3_convergence.png", dpi=140)
plt.close(fig)

print("figures written to", OUT)
