#!/usr/bin/env python3
"""Generate report figures for DEM-TAYLOR-COUETTE-GRANULAR (m30948).

Reads results.json (programmatic, zero hand-copy) and writes:
  fig_profile.png  - binned v_theta(r) vs the narrow-gap + exact Newtonian
                     Couette solutions.
  fig_snapshot.png - particle snapshot (position + tangential velocity).
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BENCH = Path(__file__).resolve().parent
res = json.loads((BENCH / "results.json").read_text())
got = res["got"]
ref = res["ref"]
p = res["params"]

Ri, Ro, Omega = p["Ri"], p["Ro"], p["Omega"]
rm = 0.5 * (Ri + Ro)

# reference profiles
r = np.linspace(Ri, Ro, 400)
v_narrow = Omega * Ri * (r - Ri) / (Ro - Ri)                      # L&L Sec.29
v_exact = Omega * Ri**2 * (Ro**2 - r**2) / (r * (Ro**2 - Ri**2))  # exact Newtonian

# --- figure 1: velocity profile -------------------------------------------
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(r, v_narrow, "b--", lw=2, label="narrow-gap Couette (ref 0.025)")
ax.plot(r, v_exact, "g:", lw=2, label="exact Newtonian Couette")
bin_r = np.array(got["profile_r"])
bin_v = np.array(got["profile_vtheta"])
bin_n = np.array(got["profile_n"])
ax.plot(bin_r, bin_v, "ro-", ms=7, lw=1.5,
        label=f"DEM binned (R$^2$={got['velocity_profile_linearity_R2']:.3f})")
# linear fit
a, c = np.polyfit(bin_r, bin_v, 1)
ax.plot(r, a * r + c, "k-", lw=1, alpha=0.6,
        label=f"linear fit (slope {a:.2f} 1/s)")
ax.axvline(rm, color="gray", lw=0.8, ls=":")
ax.annotate(f"v_mid={got['velocity_mid_gap']:.4f}\nref=0.025",
            xy=(rm, got["velocity_mid_gap"]), xytext=(rm + 0.0004, 0.03),
            arrowprops=dict(arrowstyle="->", lw=0.8), fontsize=9)
ax.set_xlabel("r (m)")
ax.set_ylabel(r"$v_\theta$ (m/s)")
ax.set_title("Granular Taylor-Couette: tangential velocity profile")
ax.legend(fontsize=8, loc="upper right")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(BENCH / "fig_profile.png", dpi=130)
plt.close(fig)
print("wrote fig_profile.png")

# --- figure 2: snapshot (if positions available) --------------------------
snap = got.get("snapshot")
if snap:
    pos = np.array(snap["pos"])
    vth = np.array(snap["vtheta"])
    fig, ax = plt.subplots(figsize=(6, 6))
    sc = ax.scatter(pos[:, 0], pos[:, 1], c=vth, cmap="viridis", s=12)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Particle snapshot (color = $v_\\theta$)")
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label(r"$v_\theta$ (m/s)")
    fig.tight_layout()
    fig.savefig(BENCH / "fig_snapshot.png", dpi=130)
    plt.close(fig)
    print("wrote fig_snapshot.png")
else:
    print("no snapshot in results.json; skipping fig_snapshot.png")
