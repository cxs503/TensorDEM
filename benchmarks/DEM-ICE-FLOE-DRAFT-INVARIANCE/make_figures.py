#!/usr/bin/env python3
"""Generate the m30564 report figures from the machine-written results.json.

Figures (all numbers injected from the artifact, zero hand-copy):
  fig1_draft_invariance.png  -- f_sub (draft fraction) for 3 shapes x 4
                                orientations vs the Archimedes line 0.9
  fig2_heave_decay.png       -- free-decay heave trajectory (hex floe) vs
                                the analytic waterplane-stiffness period
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tensordem.buoyancy_wet import WetCouplingConfig
from tensordem.floe_buoyancy import (
    RigidHeaveFloe, hex_lattice_floe, discrete_stiffness,
    analytic_heave_period,
)

RES = json.load(open(ROOT / "artifacts/DEM-ICE-FLOE-DRAFT-INVARIANCE/results.json"))
OUT = ROOT / "artifacts/DEM-ICE-FLOE-DRAFT-INVARIANCE"
OUT.mkdir(parents=True, exist_ok=True)

RHO_ICE, RHO_WATER, G, TH, R = 900.0, 1000.0, 9.81, 1.0, 0.1
N = 100


def cfg(wet=0.0):
    return WetCouplingConfig(enabled=True, water_density=RHO_WATER, gravity=G,
                             water_level=0.0, wet_drag_coeff=wet)


# ---- fig 1: draft invariance ------------------------------------------------
fig1, ax1 = plt.subplots(figsize=(7, 4))
names = list(RES["static_results"].keys())
f_subs = [RES["static_results"][k]["f_sub"] for k in names]
colors = ["#4C72B0", "#DD8452", "#55A868"]
bar_colors = [colors[0] if "hex" in k else (colors[1] if "slab" in k else colors[2])
              for k in names]
ax1.bar(range(len(names)), f_subs, color=bar_colors, alpha=0.85)
ax1.axhline(RHO_ICE / RHO_WATER, color="k", ls="--", lw=1.2,
            label=f"Archimedes rho_i/rho_w = {RHO_ICE/RHO_WATER}")
ax1.set_xticks(range(len(names)))
ax1.set_xticklabels([k.replace("_o", " o") for k in names], rotation=45, ha="right", fontsize=8)
ax1.set_ylabel("draft fraction  f_sub = V_sub/V")
ax1.set_ylim(0.88, 0.92)
ax1.set_title("DEM-ICE-FLOE-DRAFT-INVARIANCE: shape/orientation invariance "
              f"(spread {RES['draft_spread_rel']:.1e})")
ax1.legend()
fig1.tight_layout()
fig1.savefig(OUT / "fig1_draft_invariance.png", dpi=150)

# ---- fig 2: heave free decay (hex) ------------------------------------------
hex_off = hex_lattice_floe(R, N)
mass = RHO_ICE * math.pi * R ** 2 * TH * N
y_eq = RES["heave_results"]["hex_lattice"]["y_eq_settled"]
k = discrete_stiffness(hex_off, R, TH, RHO_ICE, cfg(), y_eq)
t_an = analytic_heave_period(mass, k)
dt = 0.001
n_run = int(3 * t_an / dt)
floe = RigidHeaveFloe(hex_off, R, TH, RHO_ICE, cfg(0.0), dt, y0=y_eq + 0.02)
floe.run(n_run, record_every=20)
t = np.array(floe.trajectory.t)
y = np.array(floe.trajectory.y)

fig2, ax2 = plt.subplots(figsize=(7, 4))
ax2.plot(t, y - y_eq, color="#4C72B0", lw=1.5, label="DEM heave (undamped)")
# analytic envelope: y = A cos(2 pi t / T)
t_fine = np.linspace(0, t[-1], 500)
ax2.plot(t_fine, 0.02 * np.cos(2 * np.pi * t_fine / t_an), "r--", lw=1.2,
         label=f"analytic T = {t_an:.4f} s")
ax2.axhline(0, color="k", lw=0.8)
ax2.set_xlabel("t (s)")
ax2.set_ylabel("heave displacement  y - y_eq (m)")
ax2.set_title(f"Free-decay heave (hex): T_meas={RES['heave_results']['hex_lattice']['t_measured']:.4f} s "
              f"vs T_an={t_an:.4f} s (ratio {RES['heave_results']['hex_lattice']['period_ratio']:.4f})")
ax2.legend()
fig2.tight_layout()
fig2.savefig(OUT / "fig2_heave_decay.png", dpi=150)

print("figures written:", OUT / "fig1_draft_invariance.png", OUT / "fig2_heave_decay.png")
