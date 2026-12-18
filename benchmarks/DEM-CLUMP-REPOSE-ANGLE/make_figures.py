#!/usr/bin/env python3
"""Make R3 figures for DEM-CLUMP-REPOSE-ANGLE (m32722).

Reads the run's results.json (measurement data) and draws:
1. fig_repose_comparison.png -- measured pile angles (profile/hull) vs the
   literature references (30 deg clump / 22 deg sphere), with the 20% tol band.
2. fig_pile_shape.png -- pile aspect (peak height vs max radius) for the clump
   and the sphere, showing the flat-disc vs column morphology.

Writes the PNGs into benchmarks/DEM-CLUMP-REPOSE-ANGLE/.
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
res = json.loads((ROOT / "benchmarks" / "DEM-CLUMP-REPOSE-ANGLE" / "results.json").read_text())

REF = {"clump": 30.0, "sphere": 22.0}
TOL = 0.2

# --- fig 1: repose angle comparison --------------------------------------- #
fig, ax = plt.subplots(figsize=(6, 4))
shapes = ["clump", "sphere"]
for i, s in enumerate(shapes):
    m = res["runs"][s]["seed0"]["measurement"]
    prof = m["angle_profile_deg"]
    hull = m["angle_hull_deg"]
    # plot the measurable estimators (NaN -> skip)
    vals = []
    labels = []
    if np.isfinite(prof):
        vals.append(prof); labels.append("profile")
    if np.isfinite(hull):
        vals.append(hull); labels.append("hull")
    for v, lab in zip(vals, labels):
        ax.bar(i + 0.15 * (0 if lab == "profile" else 1), v, width=0.12,
               color="#d62728" if lab == "profile" else "#ff7f0e",
               label=f"{s} {lab}" if i == 0 else None)
    # reference
    ax.plot([i - 0.2, i + 0.2], [REF[s], REF[s]], "k--", lw=1.5)
    ax.text(i, REF[s] + 1, f"ref {REF[s]:.0f} deg", ha="center", fontsize=9)
    # tolerance band
    ax.fill_between([i - 0.25, i + 0.25], REF[s] * (1 - TOL), REF[s] * (1 + TOL),
                    color="green", alpha=0.15)
ax.set_xticks(range(len(shapes)))
ax.set_xticklabels(["clump\n(3-satellite)", "sphere\n(equal volume)"])
ax.set_ylabel("repose angle [deg]")
ax.set_ylim(0, 40)
ax.set_title("DEM-CLUMP-REPOSE-ANGLE R3 (m32776): measured vs reference\n"
             "(green band = 20% rel tolerance)")
ax.legend(loc="upper right", fontsize=8)
fig.tight_layout()
fig.savefig(ROOT / "benchmarks" / "DEM-CLUMP-REPOSE-ANGLE" / "fig_repose_comparison.png", dpi=120)
plt.close(fig)

# --- fig 2: pile shape (peak vs max radius) -------------------------------- #
fig, ax = plt.subplots(figsize=(6, 4))
for s in shapes:
    m = res["runs"][s]["seed0"]["measurement"]
    peak = m["peak_height"]
    rmax = m["max_radius"]
    ax.scatter(rmax, peak, s=120, label=s, marker="o" if s == "clump" else "s")
    # aspect-ratio guide lines (repose angle = atan(peak/rmax))
    for ang in (5, 10, 20, 30):
        ax.plot([0, 0.12], [0, 0.12 * np.tan(np.radians(ang))], ":", color="gray", lw=0.8)
        ax.text(0.115, 0.115 * np.tan(np.radians(ang)) + 0.002, f"{ang} deg",
                fontsize=7, ha="right", color="gray")
ax.set_xlabel("max radius [m]")
ax.set_ylabel("peak height [m]")
ax.set_xlim(0, 0.12)
ax.set_ylim(0, 0.16)
ax.set_title("Pile morphology: peak height vs max radius\n"
             "(clump = flat spread disc, sphere = tall column)")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(ROOT / "benchmarks" / "DEM-CLUMP-REPOSE-ANGLE" / "fig_pile_shape.png", dpi=120)
plt.close(fig)

print("figures written")
