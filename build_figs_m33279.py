#!/usr/bin/env python3
"""m33279: generate report figures for the independent-review rerun.

Reads the m33279 rerun results.json (programmatic, zero hand-copy) and draws:
  1. velocity_profile.png  — v_x(z) binned profile with the shear-band window
  2. jump_vs_ref.png       — measured jump vs Bagnold reference + 30% band
"""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.join(_HERE, "artifacts",
                    "DEM-GRANULAR-SHEAR-BAND-VELOCITY-r2-m33279", "results.json")
_OUT = os.path.join(_HERE, "docs", "m33279")
os.makedirs(_OUT, exist_ok=True)

d = json.load(open(_RES))
bc = np.array(d["velocity_profile"]["bin_centers"])
vx = np.array([v if v is not None else np.nan for v in d["velocity_profile"]["vx_mean"]])
vx_std = np.array([v if v is not None else np.nan for v in d["velocity_profile"]["vx_std"]])
jump = d["measured"]["velocity_jump_band"]
ref = d["reference"]["value"]
tol = d["verdict"]["tolerance"]
rel = d["verdict"]["rel_error"]
g = 9.81
W = d["box_x"]
upper = math.sqrt(g * W)

# ---- figure 1: velocity profile -------------------------------------------
fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.errorbar(bc, vx, yerr=vx_std, fmt="o-", capsize=3, ms=4,
            label=r"$v_x(z)$ (time-avg, $\pm$1$\sigma$)")
ax.axhline(ref, color="tab:red", ls="--", lw=1.2,
           label=f"Bagnold ref {ref:.3f} m/s")
ax.axhspan(ref * (1 - tol), ref * (1 + tol), color="tab:red", alpha=0.12,
           label=f"±{tol:.0%} band")
ax.axhline(upper, color="tab:gray", ls=":", lw=1,
           label=f"upper $\\sqrt{{gW}}$={upper:.2f} m/s")
ax.set_xlabel("z (m)")
ax.set_ylabel(r"$v_x$ (m/s)")
ax.set_title("Granular shear band: velocity profile (m33279 rerun)")
ax.legend(fontsize=8, loc="upper left")
ax.set_ylim(-0.02, 0.30)
fig.tight_layout()
fig.savefig(os.path.join(_OUT, "velocity_profile.png"), dpi=150)
plt.close(fig)

# ---- figure 2: jump vs reference -------------------------------------------
fig, ax = plt.subplots(figsize=(5.5, 4.0))
x = ["measured\njump", "Bagnold\nref"]
y = [jump, ref]
bars = ax.bar(x, y, color=["tab:blue", "tab:red"], width=0.5)
ax.axhline(ref * (1 + tol), color="k", ls="--", lw=1,
           label=f"tol +{tol:.0%} = {ref*(1+tol):.3f}")
ax.axhline(ref * (1 - tol), color="k", ls="--", lw=1,
           label=f"tol -{tol:.0%} = {ref*(1-tol):.3f}")
for b, v in zip(bars, y):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.4f}",
            ha="center", fontsize=9)
ax.set_ylabel("velocity jump (m/s)")
ax.set_title(f"rel.error = {rel*100:.1f}%  (tolerance {tol*100:.0f}%)")
ax.legend(fontsize=8)
ax.set_ylim(0, 0.20)
fig.tight_layout()
fig.savefig(os.path.join(_OUT, "jump_vs_ref.png"), dpi=150)
plt.close(fig)

print("figures written to", _OUT)
print("jump=%.6f rel=%.6f upper=%.4f" % (jump, rel, upper))
