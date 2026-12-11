#!/usr/bin/env python3
"""Generate M vs phi plot for DEM-ICE-FLOE-ROLL-STIFFNESS benchmark."""
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from tensordem.floe_6dof import righting_moment
from tensordem.ice_channel import WaterEnvironment

# Load results
results_path = os.path.join(os.path.dirname(__file__), "results.json")
with open(results_path) as f:
    results = json.load(f)

R = results["params"]["R_m"]
t = results["params"]["t_m"]
rho_ice = results["params"]["rho_ice_kg_m3"]
rho_water = results["params"]["rho_water_kg_m3"]
g = results["params"]["g_m_s2"]

water = WaterEnvironment(water_density=rho_water, ice_density=rho_ice, gravity=g)

# Benchmark points
tilt_rad = results["measured"]["tilt_rad"]
tilt_deg = [math.degrees(p) for p in tilt_rad]
M_num = results["measured"]["righting_moment_Nm"]

# Analytic k_phi
k_phi = results["reference"]["k_phi_Nm_rad"]

# Generate smooth curve for comparison
phi_fine = np.linspace(0, math.radians(5), 200)
M_fine = []
for phi in phi_fine:
    M_fine.append(righting_moment(R, t, phi, water))
M_fine = np.array(M_fine)

# Analytic linear: M = k_phi * phi
M_linear = k_phi * phi_fine

# --- Plot ---
fig, ax = plt.subplots(figsize=(8, 6))

# Numerical benchmark points
ax.scatter(tilt_rad, M_num, color="red", s=100, zorder=5, label="DEM numerical (0.1°, 0.2°, 0.3°)")

# Full numerical curve
ax.plot(phi_fine * 180 / math.pi, M_fine, color="blue", linewidth=2, label="DEM full nonlinear")

# Analytic linear
ax.plot(phi_fine * 180 / math.pi, M_linear, color="green", linewidth=2, linestyle="--",
        label=f"Analytic linear: M = {k_phi:.1f}·φ")

# Annotate benchmark points
for i, (phi, M) in enumerate(zip(tilt_rad, M_num)):
    ax.annotate(f"({tilt_deg[i]:.1f}°, {M:.1f} Nm)",
                xy=(phi, M), xytext=(5, 10), textcoords="offset points",
                fontsize=9, color="red")

ax.set_xlabel("Heel angle φ (deg)", fontsize=12)
ax.set_ylabel("Righting moment M (N·m)", fontsize=12)
ax.set_title("Floating Ice Floe: Roll Restoring Moment vs Heel Angle\n"
             f"R={R} m, t={t} m, ρ_ice/ρ_water=0.9, GM={results['reference']['GM_m']:.4f} m",
             fontsize=13)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

# Add error annotation
err = results["errors"]["k_phi_rel_error_pct"]
ax.text(0.02, 0.95, f"k_phi error: {err}", transform=ax.transAxes,
        fontsize=11, verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8))

out_path = os.path.join(os.path.dirname(__file__), "M_vs_phi.png")
fig.savefig(out_path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Plot saved to {out_path}")
