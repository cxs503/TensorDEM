#!/usr/bin/env python3
"""Generate report figures for DEM-THERMAL-CHAIN-CONDUCTION benchmark."""
import json
import math
import os
import base64
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
_SRC = os.path.join(_REPO_ROOT, "src")
import sys
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from tensordem.thermal.contact_chain import (
    ThermalChain, ChainCase, analytic_chain_temperature,
    chain_resistance, chain_effective_conductivity,
    hertz_contact_radius, contact_constriction_resistance, sphere_bulk_resistance
)

# Load results
with open(os.path.join(_THIS_DIR, "results.json")) as f:
    res = json.load(f)

params = res["params"]
refs = res["references"]
solver = res["solver_results"]

R = params["radius_m"]
N = params["n_spheres"]
k = params["solid_conductivity_w_per_mk"]
dT = params["temperature_difference_k"]
F = params["axial_force_n"]
nu = params["poisson_ratio"]
E = params["elastic_modulus_pa"]

# Re-run solver to get temperature field
case_obj = ChainCase(
    n_spheres=N, radius=R, conductivity=k, contact_force=F,
    youngs=E, poisson=nu, t_hot=0.5*dT, t_cold=-0.5*dT, cells_per_sphere=1
)
chain = ThermalChain(case_obj)
temperature = chain.solve_steady()
t_analytic = analytic_chain_temperature(N, case_obj.contact_radius, R, k, 1, case_obj.t_hot, case_obj.t_cold)

# Figure 1: Temperature profile
fig, ax = plt.subplots(figsize=(8, 5))
x_nodes = np.arange(len(temperature)) * 2 * R / len(temperature)
ax.plot(x_nodes, temperature, 'o-', label='TensorDEM Solver', markersize=4, linewidth=1.5)
ax.plot(x_nodes, t_analytic, 'r--', label='Analytic Closed-Form', linewidth=2)
ax.set_xlabel('Position along chain (m)')
ax.set_ylabel('Temperature (K)')
ax.set_title('Steady-State Temperature Profile: 1-D Particle Chain (N=20)')
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(_THIS_DIR, "fig1_temperature_profile.png"), dpi=150)
plt.close(fig)

# Figure 2: Resistance breakdown
fig, ax = plt.subplots(figsize=(8, 5))
R_c = refs["contact_resistance_R_c_K_W"]
R_s = refs["sphere_bulk_resistance_R_s_K_W"] if "sphere_bulk_resistance_R_s_K_W" in refs else sphere_bulk_resistance(R, k)
R_chain = refs["chain_resistance_R_chain_K_W"]

# Components
n_contacts = N - 1
total_contact_res = n_contacts * R_c
total_solid_res = N * R_s

labels = ['Contact Resistances\n(%d × R_c)' % n_contacts, 'Solid Resistances\n(%d × R_s)' % N, 'Total R_chain']
values = [total_contact_res, total_solid_res, R_chain]
colors = ['#ff9999', '#66b3ff', '#99ff99']

bars = ax.bar(labels, values, color=colors, edgecolor='black', linewidth=1.2)
ax.set_ylabel('Thermal Resistance (K/W)')
ax.set_title('Resistance Breakdown: Hertz Constrictions vs Solid Bulk')
for bar, val in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 200,
            f'{val:.2f}', ha='center', va='bottom', fontsize=10)
ax.grid(True, axis='y', alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(_THIS_DIR, "fig2_resistance_breakdown.png"), dpi=150)
plt.close(fig)

# Figure 3: k_eff/k convergence vs N (sensitivity)
fig, ax = plt.subplots(figsize=(8, 5))
N_vals = np.arange(2, 101)
k_eff_ratios = []
for n in N_vals:
    a_c = hertz_contact_radius(F, R, E, nu)
    k_eff = chain_effective_conductivity(n, a_c, R, k)
    k_eff_ratios.append(k_eff / k)

ax.plot(N_vals, k_eff_ratios, 'b-', linewidth=2, label='Finite-N Closed Form')
ax.axhline(y=refs["effective_conductivity_ratio_infN_limit"], color='r', linestyle='--',
           label='Infinite-N Limit (R1 spec)', linewidth=1.5)
ax.axvline(x=N, color='gray', linestyle=':', alpha=0.5)
ax.set_xlabel('Number of Spheres (N)')
ax.set_ylabel('Effective Conductivity Ratio (k_eff / k)')
ax.set_title('k_eff/k Convergence vs Chain Length')
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(_THIS_DIR, "fig3_keff_convergence.png"), dpi=150)
plt.close(fig)

# Encode figures
def encode_png(path):
    with open(path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')

figures = [
    {"name": "fig1_temperature_profile.png", "caption": "Steady-state temperature profile matching analytic closed-form to machine precision.", "png_base64": encode_png(os.path.join(_THIS_DIR, "fig1_temperature_profile.png"))},
    {"name": "fig2_resistance_breakdown.png", "caption": "Resistance breakdown showing constriction dominance (R_c >> R_s).", "png_base64": encode_png(os.path.join(_THIS_DIR, "fig2_resistance_breakdown.png"))},
    {"name": "fig3_keff_convergence.png", "caption": "k_eff/k convergence: finite-N value approaches infinite-N limit as N increases.", "png_base64": encode_png(os.path.join(_THIS_DIR, "fig3_keff_convergence.png"))}
]

# Save figures metadata for report generation
with open(os.path.join(_THIS_DIR, "figures_meta.json"), 'w') as f:
    json.dump(figures, f, indent=2)

print("Figures generated successfully.")
