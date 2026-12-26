#!/usr/bin/env python3
"""Generate audit figures for the m35450 independent re-review.

  audit_fig_profile.png    radial deflection profile: fresh FEM run vs the
                           independent reference (point Kelvin + circular patch,
                           2-D quadrature) with the plate/design probe radii marked.
  audit_fig_refagree.png   reference-value agreement: my independent methods
                           (point / patch-2D a_plate / patch-2D a_design /
                           patch-tan) vs the previous mission's four routes.
"""
import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
res = json.load(open(HERE / "results.json"))
ind = json.load(open(HERE / "audit_independent_ref.json"))
refc = json.load(open(HERE / "ref_check.json"))

l_plate = ind["derived"]["l_plate_m"]
l_design = ind["derived"]["l_design_m"]

# ---------------------------------------------------------------- profile fig
base = res["routes"]["plate_fem/baseline"]
prof_r = np.array(base["profile"]["r_m"])
prof_w = np.array(base["profile"]["w_m"])

# independent reference profile (point Kelvin + patch 2D a_design), fine grid
from scipy.special import kei
D = ind["derived"]["D_Nm"]; k_f = ind["derived"]["k_N_per_m3"]; P = 10000.0
a_design = ind["derived"]["a_design_m"]
rr = np.linspace(0.05, 3.5 * l_plate, 400)
w_point = -(P * l_plate**2 / (2 * math.pi * D)) * kei(rr / l_plate)

fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=130)
ax.plot(prof_r, prof_w, "o-", ms=3, lw=1.4, color="tab:blue",
        label="FEM Kirchhoff/ACM plate (fresh m35450 run, square patch)")
ax.plot(rr, w_point, "-", lw=2.0, color="tab:red",
        label="independent ref: point-load Kelvin  $-\\frac{Pl^2}{2\\pi D}\\,\\mathrm{kei}(r/l)$")
# patch 2D a_design at the four probe radii
for name, col in (("r_l_plate", "tab:green"), ("r_half_l_plate", "tab:green"),
                  ("r_l_design", "tab:purple"), ("r_half_l_design", "tab:purple")):
    r = ind["reference"][name]["r_m"]
    wv = ind["reference"][name]["patch_2d_a_design_m"]
    ax.plot([r], [wv], "s", ms=9, mfc="none", mec=col, mew=1.8, zorder=5)
for r, lab in ((l_plate, "$r=l_{plate}$"), (0.5 * l_plate, "$l_{plate}/2$"),
               (l_design, "$r=l_{design}$"), (0.5 * l_design, "$l_{design}/2$")):
    ax.axvline(r, color="0.7", ls=":", lw=1.0)
    ax.text(r, ax.get_ylim()[1] * 0.02, lab, rotation=90, fontsize=8,
            va="bottom", ha="right", color="0.3")
ax.set_xlabel("radius r [m]")
ax.set_ylabel("deflection w [m]")
ax.set_title("DEM-ICE-PLATE-WINKLER: FEM vs independent Kelvin reference")
ax.legend(fontsize=8, loc="upper right")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(HERE / "audit_fig_profile.png")
plt.close(fig)

# ------------------------------------------------------- reference agree fig
radii_names = ["r_half_l_plate", "r_l_plate", "r_half_l_design", "r_l_design"]
labels = ["$l_{p}/2$", "$l_{p}$", "$l_{d}/2$", "$l_{d}$"]
mine = {
    "point Kelvin": [ind["reference"][n]["point_kelvin_m"] for n in radii_names],
    "patch 2D, a=0.05$l_p$": [ind["reference"][n]["patch_2d_a_plate_m"] for n in radii_names],
    "patch 2D, a=0.05$l_d$": [ind["reference"][n]["patch_2d_a_design_m"] for n in radii_names],
    "patch tan-Hankel, a=0.05$l_p$": [ind["reference"][n]["patch_tan_a_plate_m"] for n in radii_names],
}
# previous mission R2 (module hankel patch, a=0.05*l_plate) at same radii
rmap = {n: refc["radii_m"][i] for i, n in
        enumerate(["r0", "r_half_l_plate", "r_l_plate", "r_2l", "r_half_l_design", "r_l_design"])}
r2 = refc["routes"]["R2_module_hankel_patch"]
prev = {"prev R2 module-hankel (a=0.05$l_p$)": [
    r2[1], r2[2], r2[4], r2[5]]}

fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=130)
x = np.arange(len(radii_names))
width = 0.16
allseries = {**mine, **prev}
for i, (lab, vals) in enumerate(allseries.items()):
    ax.bar(x + (i - 2) * width, vals, width=width, label=lab)
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("deflection w [m]")
ax.set_title("Reference agreement: independent (m35450) vs previous routes")
ax.legend(fontsize=7, ncol=2)
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(HERE / "audit_fig_refagree.png")
plt.close(fig)
print("written audit_fig_profile.png, audit_fig_refagree.png")
