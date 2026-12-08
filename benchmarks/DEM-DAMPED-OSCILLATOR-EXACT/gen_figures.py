#!/usr/bin/env python3
"""Generate comparison figures for DEM-DAMPED-OSCILLATOR-EXACT benchmark report.

Figures:
1. restitution vs zeta -- engine markers vs bilateral exact curve vs RK4
   clipped-law reference (the 2% gap at zeta=0.1 is the documented clip model).
2. contact duration vs zeta -- engine (overlap-positive interval) vs bilateral
   exact T_c = pi/(wn sqrt(1-zeta^2)).
3. restitution vs dt -- timestep-refinement convergence toward the RK4
   clipped-law reference.
Outputs: artifacts/DEM-DAMPED-OSCILLATOR-EXACT/*.png
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from tensordem.restitution import unilateral_contact_detail

RADIUS = 0.01
DENSITY = 7800.0
KN = 1.0e6
V0 = 1.0
OUT = pathlib.Path("artifacts/DEM-DAMPED-OSCILLATOR-EXACT")
OUT.mkdir(parents=True, exist_ok=True)

m = DENSITY * (4.0 / 3.0) * math.pi * RADIUS ** 3
wn = math.sqrt(KN / m)


def bilateral_e(zeta):
    return math.exp(-zeta * math.pi / math.sqrt(1.0 - zeta ** 2))


def bilateral_T(zeta):
    return math.pi / (wn * math.sqrt(1.0 - zeta ** 2))


def rk4_e(zeta):
    c = 2.0 * zeta * math.sqrt(KN * m)
    return unilateral_contact_detail(c, KN, m, V0, 4000).restitution


def rk4_T(zeta):
    c = 2.0 * zeta * math.sqrt(KN * m)
    return unilateral_contact_detail(c, KN, m, V0, 4000).duration


results = json.load(open("artifacts/DEM-DAMPED-OSCILLATOR-EXACT/results.json"))
zeta_scan = results["zeta_scan"]
dt_scan = results["dt_scan"]

# --- Figure 1: restitution vs zeta ---
zgrid = np.linspace(0.02, 0.25, 200)
fig, ax = plt.subplots(figsize=(5, 3.5))
ax.plot(zgrid, [bilateral_e(z) for z in zgrid], "k-", lw=1.5,
        label="bilateral exact $e=\\exp(-\\zeta\\pi/\\sqrt{1-\\zeta^2})$")
ax.plot(zgrid, [rk4_e(z) for z in zgrid], "b--", lw=1.5,
        label="RK4 clipped-law reference (engine's own law)")
zs = [z["zeta"] for z in zeta_scan]
es = [z["restitution_coefficient"] for z in zeta_scan]
ax.plot(zs, es, "ro", ms=8, label="IceDEM3D engine (measured)")
ax.axvspan(0.0, 0.12, color="green", alpha=0.08, label="<3% band (zeta<=0.12)")
ax.set_xlabel("damping ratio $\\zeta$")
ax.set_ylabel("restitution $e$")
ax.set_title("DEM-DAMPED-OSCILLATOR-EXACT: restitution vs damping ratio")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "fig1_restitution_vs_zeta.png", dpi=100)
plt.close(fig)

# --- Figure 2: contact duration vs zeta ---
fig, ax = plt.subplots(figsize=(5, 3.5))
ax.plot(zgrid, [bilateral_T(z) for z in zgrid], "k-", lw=1.5,
        label="bilateral exact $T_c=\\pi/(\\omega_n\\sqrt{1-\\zeta^2})$")
Ts = [z["contact_duration_s"] for z in zeta_scan]
ax.plot(zs, Ts, "ro", ms=8, label="IceDEM3D engine (overlap-positive interval)")
ax.set_xlabel("damping ratio $\\zeta$")
ax.set_ylabel("contact duration $T$ [s]")
ax.set_title("DEM-DAMPED-OSCILLATOR-EXACT: contact duration vs damping ratio")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "fig2_duration_vs_zeta.png", dpi=100)
plt.close(fig)

# --- Figure 3: restitution vs dt (convergence) ---
dts = [d["dt_s"] for d in dt_scan]
es_dt = [d["restitution_coefficient"] for d in dt_scan]
e_rk4 = rk4_e(0.1)
fig, ax = plt.subplots(figsize=(5, 3.5))
ax.semilogx(dts, es_dt, "ro-", ms=8, lw=1.5, label="IceDEM3D engine")
ax.axhline(e_rk4, color="b", ls="--", lw=1.5,
           label=f"RK4 clipped-law reference $e={e_rk4:.4f}$")
ax.axhline(bilateral_e(0.1), color="k", ls=":", lw=1.5,
           label=f"bilateral exact $e={bilateral_e(0.1):.4f}$")
ax.set_xlabel("timestep $\\Delta t$ [s]")
ax.set_ylabel("restitution $e$")
ax.set_title("DEM-DAMPED-OSCILLATOR-EXACT: restitution vs timestep (zeta=0.1)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(OUT / "fig3_restitution_vs_dt.png", dpi=100)
plt.close(fig)

print("figures written to", OUT)
