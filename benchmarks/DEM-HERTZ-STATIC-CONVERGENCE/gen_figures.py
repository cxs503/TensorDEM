#!/usr/bin/env python3
"""Generate the DEM-HERTZ-STATIC-CONVERGENCE report figures (F-delta curve + convergence)."""
import json
import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))
from tensordem.dem3d import hertz_reduced_modulus, hertz_effective_radius

BENCH = pathlib.Path(__file__).resolve().parent
results = json.loads((BENCH / "results.json").read_text())

E = 70e9
nu = 0.23
R = 0.01
E_star = hertz_reduced_modulus(E, nu, rigid_counterpart=True)
R_eff = hertz_effective_radius(R, rigid_counterpart=True)
deltas = results["reference"]["delta_m"]
F_ref = results["reference"]["F_hertz_N"]

# --- Figure 1: force-displacement curve vs Hertz reference ---
fig, ax = plt.subplots(figsize=(7, 5))
delta_curve = [i * 1e-6 for i in range(0, 110)]
F_analytic = [(4 / 3) * E_star * math.sqrt(R_eff) * d ** 1.5 for d in delta_curve]
ax.plot([d * 1e5 for d in delta_curve], F_analytic, "k-", lw=2,
        label="Hertz analytic $F=(4/3)E^*\\sqrt{R^*}\\delta^{3/2}$")
for n in [1, 10, 100]:
    pts = results["curves"][str(n)]["points"]
    ax.plot([p["delta_m"] * 1e5 for p in pts], [p["F_wall_N"] for p in pts],
            "o--", ms=6, label=f"DEM substeps={n}")
ax.plot([d * 1e5 for d in deltas], F_ref, "ks", ms=8, mfc="none",
        label="Reference points (case spec)")
ax.set_xlabel("Indentation $\\delta$ ($10^{-5}$ m)")
ax.set_ylabel("Contact force $F$ (N)")
ax.set_title("Hertz static contact: force-displacement curve\n"
             "(sphere vs rigid wall, $E^*=7.391\\times10^{10}$ Pa, $R^*=0.01$ m)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(BENCH / "fig_fdelta_curve.png", dpi=150)

# --- Figure 2: convergence (max rel error vs substeps) ---
fig2, ax2 = plt.subplots(figsize=(6, 4))
subs = [1, 10, 100]
max_err = results["max_rel_error_by_substeps"]
ax2.semilogy(subs, [e * 100 for e in max_err], "o-", lw=2, ms=8)
ax2.axhline(2.0, color="r", ls="--", lw=1.5, label="rel_tol = 2%")
ax2.set_xlabel("Substeps per displacement increment")
ax2.set_ylabel("Max relative error (%)")
ax2.set_title("Quasi-static convergence: max error vs loading rate")
ax2.set_xticks(subs)
ax2.legend()
ax2.grid(alpha=0.3)
fig2.tight_layout()
fig2.savefig(BENCH / "fig_convergence.png", dpi=150)

print("wrote", BENCH / "fig_fdelta_curve.png", BENCH / "fig_convergence.png")
