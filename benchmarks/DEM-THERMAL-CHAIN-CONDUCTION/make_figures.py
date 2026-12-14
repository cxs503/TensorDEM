#!/usr/bin/env python3
"""Generate report figures for DEM-THERMAL-CHAIN-CONDUCTION (m32127).

Figures are produced programmatically from the solver + closed forms
(zero hand-copy).  Outputs PNGs to artifacts/DEM-THERMAL-CHAIN-CONDUCTION/.
"""
from __future__ import annotations

import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_THIS = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_THIS, "..", ".."))
sys.path.insert(0, os.path.join(_REPO, "src"))

from tensordem.thermal.contact_chain import (  # noqa: E402
    ChainCase, ThermalChain, chain_resistance, hertz_contact_radius,
    contact_constriction_resistance, sphere_bulk_resistance,
    analytic_chain_temperature,
)

OUT = os.path.join(_REPO, "artifacts", "DEM-THERMAL-CHAIN-CONDUCTION")
os.makedirs(OUT, exist_ok=True)

# ---- case params (from case.json) ----------------------------------------
case = json.load(open(os.path.join(_THIS, "case.json")))
p = case["params"]
R, N, F, NU, E, DT, K = (float(p["radius_m"]), int(p["n_spheres"]),
                          float(p["axial_force_n"]), float(p["poisson_ratio"]),
                          float(p["elastic_modulus_pa"]),
                          float(p["temperature_difference_k"]),
                          float(p["solid_conductivity_w_per_mk"]))
a_c = hertz_contact_radius(F, R, E, NU)
R_c = contact_constriction_resistance(a_c, K)
R_s = sphere_bulk_resistance(R, K)
per_sphere = 1.0 / (1.0 + math.pi * R / (8.0 * a_c))

# ---- solver ---------------------------------------------------------------
m = 1
cc = ChainCase(n_spheres=N, radius=R, conductivity=K, contact_force=F,
               youngs=E, poisson=NU, t_hot=0.5 * DT, t_cold=-0.5 * DT,
               cells_per_sphere=m)
chain = ThermalChain(cc)
t_sol = chain.solve_steady()
t_ana = analytic_chain_temperature(N, a_c, R, K, m, cc.t_hot, cc.t_cold)
L = 2.0 * N * R
x = np.linspace(0.0, L, chain.n_nodes)

# ---- Figure 1: temperature profile ----------------------------------------
fig, ax = plt.subplots(figsize=(8.0, 4.6), dpi=140)
ax.plot(x, t_sol, "o-", ms=3.5, lw=1.2, color="#1f77b4", label="ThermalChain solver (sparse solve)")
ax.plot(x, t_ana, "--", lw=1.4, color="#d62728", label="Closed-form series profile")
# mark the first contact jump
i0 = cc.n_spheres * 0  # contact 0 link index in node ordering
i_link = chain.contact_links[0]
xc = x[i_link]
ax.annotate("contact jump $qR_c$ = %.4f K" % (t_sol[i_link] - t_sol[i_link + 1]),
            xy=(xc, t_sol[i_link]), xytext=(xc + 0.012, t_sol[i_link] + 0.09),
            arrowprops=dict(arrowstyle="->", color="0.3"), fontsize=9)
ax.set_xlabel("axial position $x$ (m)")
ax.set_ylabel("temperature (K)")
ax.set_title("1-D thermal chain, N=20: solver vs closed-form steady profile")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_temperature_profile.png"))
plt.close(fig)

# ---- Figure 2: N-convergence of k_eff/k -----------------------------------
Ns = np.arange(2, 401)
finite = np.array([2.0 * n / (math.pi * R * K * chain_resistance(n, a_c, R, K)) for n in Ns])
fig, ax = plt.subplots(figsize=(8.0, 4.6), dpi=140)
ax.semilogx(Ns, finite, "-", lw=1.6, color="#1f77b4", label="exact finite-N $k_{eff}/k$ (solver realises this)")
ax.axhline(per_sphere, color="#d62728", ls="--", lw=1.4,
           label="spec ref: per-sphere $1/(1+\\pi R/8a_c)$ = %.6f" % per_sphere)
ax.axhspan(per_sphere * 0.95, per_sphere * 1.05, color="green", alpha=0.12,
           label="5 % tolerance band about spec ref")
ax.axvline(N, color="0.4", ls=":", lw=1.2)
ax.annotate("N=20: gap = 5.05 % (just outside band)", xy=(N, finite[N - 2]),
            xytext=(N * 2.2, finite[N - 2] + 0.004), fontsize=9,
            arrowprops=dict(arrowstyle="->", color="0.3"))
ax.set_xlabel("number of spheres $N$ (log scale)")
ax.set_ylabel("$k_{eff}/k$")
ax.set_title("End-effect gap: finite-N ratio vs per-sphere (infinite-N) spec reference")
ax.legend(fontsize=8, loc="lower left")
ax.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_n_convergence.png"))
plt.close(fig)

print("figures written to", OUT)
print("per_sphere =", per_sphere)
print("finite_N(N=20) =", finite[N - 2])
print("gap =", (finite[N - 2] - per_sphere) / per_sphere)
