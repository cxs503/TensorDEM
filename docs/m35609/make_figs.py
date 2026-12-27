#!/usr/bin/env python3
"""Figures for mission 35609 (DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP R3).

All numbers come from artifacts/.../results.json and from the in-tree solver
(RigidHeaveFloe), no hand-copy.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)

from TensorDEM.core.engine import DEMEngine  # noqa: E402
from TensorDEM.models.floe_buoyancy import RigidHeaveFloe  # noqa: E402

G, RHO_W, R, T = 9.81, 1025.0, 1.0, 0.2
res = json.load(open(os.path.join(
    ROOT, "artifacts", "DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP", "results.json")))
ratios = [0.7, 0.8, 0.9, 0.95]
keys = [f"ratio_{r}" for r in ratios]


def make_floe(ratio, model, n=500):
    eng = DEMEngine(dt=1e-5, damping=0.5, gravity=-G, k_n_override=1e8, mu=0.5)
    return RigidHeaveFloe(engine=eng, R=R, h=T, density=ratio * RHO_W,
                          water_density=RHO_W, water_level=0.0,
                          n_particles=n, volume_model=model)


# ------------------------------------------------------------------ #
# fig 1: freeboard fraction vs density ratio (ref vs devices)
fig, ax = plt.subplots(figsize=(7.0, 4.4))
x = np.array(ratios)
ref = np.array([res["ref"]["freeboard_fraction"][k] for k in keys])
cell = np.array([res["got"][k]["freeboard_fraction_discrete"] for k in keys])
ax.plot(x, ref, "k-", lw=2, label="Archimedes ref: 1 - rho_i/rho_w")
ax.plot(x, cell, "o", ms=9, mfc="none", mew=2, color="tab:blue",
        label="cell device (R3, gate)")
sc = res["convergence_ratio_0.9"]["sphere_cap"]
eng = DEMEngine(dt=1e-5, damping=0.5, gravity=-G, k_n_override=1e8, mu=0.5)
sp = []
for r in ratios:
    f = make_floe(r, "sphere_cap")
    lo, hi = -T, T
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if f.submerged_volume_particles(mid) - r * f.volume > 0:
            lo = mid
        else:
            hi = mid
    sp.append((0.5 * (lo + hi) + 0.5 * T) / T)
ax.plot(x, sp, "s", ms=7, color="tab:red",
        label="legacy sphere-cap device (R2 device)")
prod = np.array([res["got"][k]["freeboard_fraction_production"] for k in keys])
ax.plot(x, prod, "+", ms=11, color="tab:green", label="production time-integrated")
for r, c, e in zip(ratios, cell, [res["rel_error"][k]["discrete"] for k in keys]):
    ax.annotate(f"cell err {e:.1e}", (r, c), textcoords="offset points",
                xytext=(0, 12), ha="center", fontsize=8, color="tab:blue")
ax.set_xlabel("density ratio rho_i / rho_w")
ax.set_ylabel("freeboard fraction f / t")
ax.set_title("Freeboard vs density ratio: ref vs per-particle devices (n=500)")
ax.grid(alpha=0.3)
ax.legend(fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig_freeboard_sweep.png"), dpi=130)
plt.close(fig)

# ------------------------------------------------------------------ #
# fig 2: enclosed volume curve V_sub(y)/V (ratio 0.9)
f_cell = make_floe(0.9, "cell")
f_sc = make_floe(0.9, "sphere_cap")
ys = np.linspace(-0.12, 0.12, 481)
v_exact = np.array([f_cell.submerged_volume(y) / f_cell.volume for y in ys])
v_cell = np.array([f_cell.submerged_volume_particles(y) / f_cell.volume for y in ys])
v_sc = np.array([f_sc.submerged_volume_particles(y) / f_sc.volume for y in ys])
fig, ax = plt.subplots(figsize=(7.0, 4.4))
ax.plot(ys, v_exact, "k-", lw=2, label="exact cylinder pi R^2 clamp(t/2+y,0,t)/V")
ax.plot(ys, v_cell, "--", lw=2, color="tab:blue", label="cell device (R3)")
ax.plot(ys, v_sc, "-", lw=1.5, color="tab:red", label="sphere-cap device (R2)")
ax.axhline(0.9, color="gray", ls=":", lw=1)
ax.text(-0.115, 0.905, "m/(rho_w V) = 0.9", fontsize=8, color="gray")
ax.set_xlabel("floe COM height y_com [m]")
ax.set_ylabel("V_sub_particles / V_cylinder")
ax.set_title("Submerged-volume curve (ratio 0.9): waterplane of the discrete devices")
ax.grid(alpha=0.3)
ax.legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig_vsub_profile.png"), dpi=130)
plt.close(fig)

# ------------------------------------------------------------------ #
# fig 3: convergence of the freeboard error vs n_particles (ratio 0.9)
conv = res["convergence_ratio_0.9"]
fig, ax = plt.subplots(figsize=(7.0, 4.4))
for model, style in (("cell", dict(color="tab:blue", marker="o", ls="-")),
                     ("sphere_cap", dict(color="tab:red", marker="s", ls="--"))):
    rows = conv[model]
    ns = [r["n_particles"] for r in rows]
    errs = [max(r["rel_error"], 1e-13) for r in rows]
    ax.plot(ns, errs, label=model, **style)
ax.axhline(0.05, color="gray", ls=":", lw=1)
ax.text(520, 0.055, "5% gate", fontsize=8, color="gray")
ax.axvline(500, color="gray", ls="-.", lw=0.8)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("particle count n (actual locked particles)")
ax.set_ylabel("freeboard relative error (ratio 0.9)")
ax.set_title("Convergence of the per-particle device freeboard error")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig_convergence.png"), dpi=130)
plt.close(fig)

# probe json for the record
probe = {
    "ratio_0.9": {
        "y_com_m": ys.tolist(),
        "V_sub_exact_over_V": v_exact.tolist(),
        "V_sub_cell_over_V": v_cell.tolist(),
        "V_sub_sphere_cap_over_V": v_sc.tolist(),
    }
}
json.dump(probe, open(os.path.join(HERE, "probe_vsub_curves.json"), "w"))
print("figures written to", HERE)
