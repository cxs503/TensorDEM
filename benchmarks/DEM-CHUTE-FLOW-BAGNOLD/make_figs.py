#!/usr/bin/env python
"""Generate the two report figures for DEM-CHUTE-FLOW-BAGNOLD (zero hand-typed
numbers: everything is read from results.json / runs/*.json)."""
from __future__ import annotations

import glob
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = json.load(open(os.path.join(HERE, "results.json")))
PTS = sorted(RES["points"], key=lambda p: p["theta_deg"])
GF = RES["global_fit"]


def fig_scaling():
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=130)
    gd = [p["gamma_dot"] for p in PTS]
    tb = [p["tau_b"] for p in PTS]
    ax.loglog(gd, tb, "o-", color="tab:blue", lw=1.6, ms=7,
              label="measured $\\tau_b$ vs $\\dot\\gamma$ (5 angles)")
    # reference Bagnold line (n=2) through the data centroid
    lg = np.log(gd)
    lt = np.log(tb)
    gc, tc = lg.mean(), lt.mean()
    xs = np.logspace(math.log10(min(gd)) - 0.1, math.log10(max(gd)) + 0.1, 60)
    ax.loglog(xs, np.exp(tc + 2.0 * (np.log(xs) - gc)), "k--", lw=1.4,
              label="Bagnold ref: $n=2$")
    ax.loglog(xs, np.exp(tc + GF["n_global"] * (np.log(xs) - gc)), "r-",
              lw=1.4, label=f"fit: $n={GF['n_global']:.2f}$")
    for p in PTS:
        ax.annotate(f"{p['theta_deg']:.0f}$^\\circ$",
                    (p["gamma_dot"], p["tau_b"]),
                    textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xlabel(r"$\dot\gamma = U/H$  (dimensionless)")
    ax.set_ylabel(r"$\tau_b = \rho g H\sin\theta$  (dimensionless)")
    ax.set_title("DEM-CHUTE-FLOW-BAGNOLD: base stress vs shear rate\n"
                 f"fit $n={GF['n_global']:.2f}$ (ref 2, tol 15%)  "
                 f"$R^2={GF['r2']:.2f}$")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    out = os.path.join(HERE, "fig_scaling.png")
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_profiles():
    # velocity profiles need the per-run profiles; re-derive from runs is not
    # stored, so plot the measured depth-averaged U and flow depth H trends
    # against the Bagnold prediction U ~ sqrt(sin theta) (H const).
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2), dpi=130)
    th = np.array([p["theta_deg"] for p in PTS])
    U = np.array([p["U"] for p in PTS])
    H = np.array([p["H"] for p in PTS])
    ax = axes[0]
    ax.plot(th, U, "o-", color="tab:blue", label="measured $U$")
    # Bagnold: U ~ sqrt(sin theta), normalised to the 30 deg point
    ref = U[np.argmin(abs(th - 30.0))]
    s30 = math.sin(math.radians(30.0))
    ax.plot(th, ref * np.sqrt(np.sin(np.radians(th)) / s30), "k--",
            label="Bagnold $U\\propto\\sqrt{\\sin\\theta}$")
    ax.set_xlabel("inclination $\\theta$ (deg)")
    ax.set_ylabel("depth-averaged velocity $U$")
    ax.set_title("velocity vs angle")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.plot(th, H, "s-", color="tab:green", label="measured $H$")
    ax.axhline(H.mean(), color="grey", ls=":", lw=1)
    ax.set_xlabel("inclination $\\theta$ (deg)")
    ax.set_ylabel("flow depth $H$ (diameters)")
    ax.set_title("flow depth vs angle (mass-conservation: const)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(HERE, "fig_profiles.png")
    fig.savefig(out)
    plt.close(fig)
    return out


if __name__ == "__main__":
    print(fig_scaling())
    print(fig_profiles())
