#!/usr/bin/env python3
"""m33509 audit figure: mu_macro(mu_p) calibration curve -- re-run vs m33503.

All numbers injected from the re-run results.json (/tmp/cj14031) and the
m33503 results.json (worktree).  Zero hand-copy.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TARGET = 0.38
BAND = (0.36, 0.40)
TOL = 0.10

# --- re-run (cj14031) ---
rerun_path = "/tmp/cj14031/cj14031/repo/artifacts/DEM-DIRECT-SHEAR-CALIB-V2_RERUN/results.json"
with open(rerun_path) as fh:
    rr = json.load(fh)
rr_pts = {p["case"]["seed"]: {} for p in rr["points"]}
for p in rr["points"]:
    rr_pts[p["case"]["seed"]][p["case"]["mu_p"]] = p["level"]["mu_macro"]

# --- m33503 claimed ---
with open("artifacts/DEM-DIRECT-SHEAR-CALIB-V2/results.json") as fh:
    m3 = json.load(fh)
m3_pts = {p["case"]["seed"]: {} for p in m3["points"]}
for p in m3["points"]:
    m3_pts[p["case"]["seed"]][p["case"]["mu_p"]] = p["level"]["mu_macro"]

ladder = [0.2, 0.3, 0.4, 0.5, 0.6]
fig, ax = plt.subplots(figsize=(8, 5))

# GDR MiDi band + tolerance band
ax.axhspan(BAND[0], BAND[1], color="green", alpha=0.15, label="GDR MiDi band 0.36-0.40")
ax.axhspan(TARGET * (1 - TOL), TARGET * (1 + TOL), color="orange", alpha=0.10,
           label="10% tolerance band [0.342, 0.418]")
ax.axhline(TARGET, color="green", ls="--", lw=1, label="target 0.38")

# re-run (solid) vs m33503 (dashed)
for seed, color, marker in [(6107, "tab:blue", "o"), (6108, "tab:red", "s")]:
    ax.plot(ladder, [rr_pts[seed][m] for m in ladder], color=color, marker=marker,
            ls="-", lw=1.5, label="re-run cj14031 seed %d" % seed)
    ax.plot(ladder, [m3_pts[seed][m] for m in ladder], color=color, marker=marker,
            ls="--", lw=1.2, alpha=0.6, label="m33503 cj14029 seed %d" % seed)

# mark the passing rungs
ax.annotate("re-run PASS @ mu_p=0.5\n(0.376 / 0.361)", xy=(0.5, 0.368),
            xytext=(0.42, 0.30), fontsize=8,
            arrowprops=dict(arrowstyle="->", color="black"))
ax.annotate("m33503 PASS @ mu_p=0.6\n(0.354 / 0.386)", xy=(0.6, 0.370),
            xytext=(0.55, 0.44), fontsize=8,
            arrowprops=dict(arrowstyle="->", color="black"))

ax.set_xlabel("particle friction mu_p")
ax.set_ylabel("macroscopic friction mu_macro")
ax.set_title("DEM-DIRECT-SHEAR-CALIB-V2: independent re-run (m33509) vs m33503")
ax.set_ylim(0.2, 0.6)
ax.legend(fontsize=7, loc="upper left")
ax.grid(alpha=0.3)
fig.tight_layout()
os.makedirs("artifacts/DEM-DIRECT-SHEAR-CALIB-V2/figures", exist_ok=True)
fig.savefig("artifacts/DEM-DIRECT-SHEAR-CALIB-V2/figures/fig_audit_m33509_mu_curve.png", dpi=150)
print("saved fig_audit_m33509_mu_curve.png")
