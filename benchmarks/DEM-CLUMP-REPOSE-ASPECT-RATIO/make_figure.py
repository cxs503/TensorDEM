#!/usr/bin/env python3
"""Diagnostic figure for DEM-CLUMP-REPOSE-ASPECT-RATIO (R2, FAIL).

Reads results.json (zero hand-copy) and plots:
  (a) raw angle_profile_deg per seed vs the Ai et al. (2011) references
      (sphere 22 deg, clump 30 deg / 25-35 band) -- all runs non-quiesced;
  (b) peak_height / max_radius vs the physical box (0.7 m tall, 0.15 m
      half-width) -- showing the particle-ejection failure mode.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
res = json.loads((HERE / "results.json").read_text())
rows = res["rows"]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# (a) raw angles vs references
ax = axes[0]
for shape, c in (("sphere", "C0"), ("clump", "C3")):
    rs = [r for r in rows if r["shape"] == shape]
    ang = [r["angle_profile_deg"] for r in rs if r["angle_profile_deg"] is not None]
    if ang:
        ax.scatter([shape]*len(ang), ang, s=70, c=c, zorder=3, label=f"{shape} (non-quiesced)")
        ax.text(shape, max(ang)+1, f"mean {np.mean(ang):.1f} deg", ha="center", fontsize=9)
ax.axhline(22.0, color="C1", ls="--", lw=1.5, label="Ai 2011 sphere 22 deg")
ax.axhspan(25.0, 35.0, color="C2", alpha=0.15, label="Ai 2011 clump band 25-35")
ax.axhline(30.0, color="C2", ls=":", lw=1.5, label="Ai 2011 clump 30 deg")
ax.set_xticks([0, 1]); ax.set_xticklabels(["sphere", "clump"])
ax.set_ylabel("angle_profile_deg [deg]")
ax.set_ylim(0, 100)
ax.set_title("(a) raw measured angle -- all runs non-quiesced")
ax.legend(loc="upper left", fontsize=8)
ax.grid(alpha=0.3)

# (b) peak_height / max_radius vs physical box
ax = axes[1]
for shape, c in (("sphere", "C0"), ("clump", "C3")):
    rs = [r for r in rows if r["shape"] == shape]
    ph = [r["peak_height"] for r in rs]
    mr = [r["max_radius"] for r in rs]
    ax.scatter([shape]*len(ph), ph, s=70, c=c, zorder=3, label=f"{shape} peak_height")
    ax.scatter([shape]*len(mr), mr, s=70, c=c, marker="x", zorder=3, label=f"{shape} max_radius")
ax.axhline(0.7, color="k", ls="--", lw=1.5, label="box height 0.7 m")
ax.axhline(0.15, color="k", ls=":", lw=1.5, label="box half-width 0.15 m")
ax.set_xticks([0, 1]); ax.set_xticklabels(["sphere", "clump"])
ax.set_ylabel("extent [m]")
ax.set_yscale("log")
ax.set_title("(b) heap extent vs physical box -- particle ejection")
ax.legend(loc="upper left", fontsize=8)
ax.grid(alpha=0.3, which="both")

fig.suptitle("DEM-CLUMP-REPOSE-ASPECT-RATIO R2 -- FAIL (no quiesced measurement)", fontsize=12)
fig.tight_layout()
out = HERE / "fig_repose_angle.png"
fig.savefig(out, dpi=150)
print("wrote", out)
