#!/usr/bin/env python3
"""Build the R4-PLATEAU report figure from the diagnostic (phi=0.20) results.

The specified case (phi=0.05) produced no points (solver rejected the bed), so the
figure shows the closest-allowed dilute diagnostic (phi=0.20): tau* vs gdot on a
log-log axis, with the two physics gates (overlap<0.05, kinetic>=0.5) marked.
"""
import base64
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ART = HERE.parent.parent / "artifacts" / "DEM-SHEAR-CAMPBELL-R4-PLATEAU"

d = json.load(open(ART / "results_diagnostic_phi020.json"))
pts = d["points"]
gd = np.array([p["gamma_dot"] for p in pts])
ts = np.array([p["tau_star"] for p in pts])
ov = np.array([p["max_overlap_ratio"] for p in pts])
ki = np.array([p["kinetic_stress_share"] for p in pts])
gated = [p for p in pts if p["max_overlap_ratio"] < 0.05
         and p["kinetic_stress_share"] >= 0.5]
gg = np.array([p["gamma_dot"] for p in gated])
gt = np.array([p["tau_star"] for p in gated])

fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=150)
ax.loglog(gd, ts, "o-", color="#444", lw=1.5, ms=7,
          label="all 7 gdot points (phi=0.20 diagnostic)")
if gg.size:
    ax.loglog(gg, gt, "s", color="tab:green", ms=11, mfc="none", mew=2.2,
              label="gated (overlap<0.05, kinetic>=0.5)")
    mean_ts = float(np.mean(gt))
    ax.axhline(mean_ts, color="tab:green", ls=":", lw=1.2)
    ax.text(gd[0] * 1.05, mean_ts * 1.06,
            f"mean tau* = {mean_ts:.4f}\nflatness = {d['plateau']['flatness']:.3f}",
            fontsize=8, color="tab:green")
# annotate the gate-excluded high-gdot end
ax.annotate("overlap gate excludes\ngdot>=4 (ov 0.052..0.424)",
            xy=(gd[-1], ts[-1]), xytext=(gd[2], ts[0] * 2.2),
            fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8), color="tab:red")
ax.set_xlabel("shear rate  gdot  (1/s)")
ax.set_ylabel("tau* = tau / (rho d$^2$ gdot$^2$)")
ax.set_title("R4-PLATEAU diagnostic (phi=0.20): tau* vs gdot\n"
             "specified phi=0.05 rejected by solver (floor 0.20) -> no points",
             fontsize=9)
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=8, loc="lower left")
fig.tight_layout()
png = HERE / "fig_tau_star_vs_gdot_phi020.png"
fig.savefig(png)
print("saved", png)
b64 = base64.b64encode(png.read_bytes()).decode()
json.dump({"b64": b64, "bytes": len(b64)}, open(HERE / "fig_b64.json", "w"))
print("b64 bytes:", len(b64))
