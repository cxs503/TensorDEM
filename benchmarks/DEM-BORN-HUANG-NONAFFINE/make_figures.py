#!/usr/bin/env python3
"""Figures for the DEM-BORN-HUANG-NONAFFINE report (m31375).

All numbers are read from results.json (zero hand-copy). Two figures:

* fig1 -- the diatomic chain with its two inequivalent bonds and the
  displacement field under unit axial strain: affine (Cauchy-Born) vs
  Born-Huang relaxed (internal strain), i.e. the field-quantity view.
* fig2 -- the relaxed/affine ratio as a function of the stiffness ratio
  k1/k2: closed-form curve vs solver points (comparison against the
  analytic reference).
"""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from tensordem import born_huang as bh  # noqa: E402

results = json.loads((HERE / "results.json").read_text())
p = results["params"]
L, k1, k2 = p["bond_length_L"], p["stiffness_one_k1"], p["stiffness_two_k2"]
checks = results["checks"]

# ---------------------------------------------------------------- fig 1
n_cells = 8
xs = []
labels = []
for i in range(n_cells):
    xs.append(2 * L * i)
    labels.append("A")
    xs.append(2 * L * i + L)
    labels.append("B")
xs = np.array(xs)
lab = np.array(labels)
eps = 1.0
u_int = L * (k1 - k2) / (2.0 * (k1 + k2))
internal_field = np.where(lab == "A", u_int, -u_int)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2),
                               gridspec_kw={"width_ratios": (1.25, 1)})
for i in range(len(xs) - 1):
    k = k1 if labels[i] == "A" else k2
    ax1.plot([xs[i], xs[i + 1]], [0, 0], color="0.35", lw=2.2)
    ax1.text(0.5 * (xs[i] + xs[i + 1]), 0.16, f"k{'1' if k == k1 else '2'}",
             ha="center", fontsize=8, color="0.3")
ax1.scatter(xs, np.zeros_like(xs), s=110,
            c=np.where(lab == "A", "tab:blue", "tab:red"), zorder=3)
ax1.text(xs[0], -0.42, "A", color="tab:blue", fontsize=9)
ax1.text(xs[1], -0.42, "B", color="tab:red", fontsize=9)
ax1.set_xlim(-0.6, xs[-1] + 0.6)
ax1.set_ylim(-0.6, 0.55)
ax1.set_xlabel("position x")
ax1.set_ylabel("u")
ax1.set_title(f"chain: bonds k1 = {k1:g} (A-B), k2 = {k2:g} (B-A')")
ax1.axis("off")

ax2.step(xs, internal_field, where="post", color="tab:green", lw=2.2)
ax2.scatter(xs, internal_field, s=26, color="tab:green", zorder=3)
ax2.axhline(0.0, color="0.6", lw=1)
ax2.fill_between(xs, 0, internal_field, step="post", alpha=0.15, color="tab:green")
ax2.annotate(f"u_int = L(k1-k2)/(2(k1+k2)) = {u_int:.4f}\n(= 1/6 for k1=2, k2=1)",
             xy=(xs[3], internal_field[3]), xytext=(xs[4] + 0.4, -0.30),
             arrowprops=dict(arrowstyle="->", color="0.3"), fontsize=9)
ax2.set_xlabel("position x")
ax2.set_ylabel("internal strain field u - eps*x")
ax2.set_title("non-affine (internal-strain) field under unit strain")
ax2.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(HERE / "fig1_displacement_field.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- fig 2
ratio = np.linspace(0.05, 20.0, 400)
closed = 4.0 * ratio / (1.0 + ratio) ** 2
solver_pts = []
for r in (0.2, 0.5, 1.0, 2.0, 5.0):
    kk1, kk2 = r, 1.0
    net = bh.diatomic_chain_bonds(1.0, kk1, kk2, cells=3)
    d = bh.bonded_lattice_analysis(net, modes=("xx",))["modes"]["xx"]
    solver_pts.append((r, d["ratio_relaxed_to_affine"]))
solver_pts = np.array(solver_pts)

fig, ax = plt.subplots(figsize=(7.2, 4.6))
ax.plot(ratio, closed, "k-", lw=2, label="closed form 4k1k2/(k1+k2)$^2$")
ax.plot(solver_pts[:, 0], solver_pts[:, 1], "o", ms=8, color="tab:red",
        label="solver (k = 0 Born-Huang engine)")
ax.axhline(1.0, color="0.6", ls=":", lw=1)
ax.text(12.5, 1.015, "k1 = k2: no internal strain", fontsize=8, color="0.4")
ax.set_xscale("log")
ax.set_xlabel("stiffness ratio k1/k2 (k2 = 1)")
ax.set_ylabel("C11_relaxed / C11_affine")
ax.set_title("Born-Huang non-affine correction vs stiffness ratio")
ax.legend(fontsize=9)
ax.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(HERE / "fig2_ratio_vs_stiffness.png", dpi=150)
plt.close(fig)

print("fig1, fig2 written")
print("gate:", {q: (c["got"], c["rel_diff"]) for q, c in checks.items()})
