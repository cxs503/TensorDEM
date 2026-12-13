#!/usr/bin/env python3
"""Generate report figures for DEM-BORN-HUANG-NONAFFINE-2D (m31844).

Figures:
1. fig1_elastic_constants.png  -- solver vs closed-form c11/c12/c66 (bar).
2. fig2_fd_convergence.png     -- log-log |C11(h)-C11_exact| vs h (order 1.94).
3. fig3_supercell_invariance.png -- c11/c12/c66 vs supercell size (flat).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from tensordem import born_huang as bh

OUT = Path(__file__).resolve().parent
K_A, K_D = 2.0, 1.0

# --- data ---
net = bh.square_lattice_bonds(1.0, (3, 3), K_A, K_D)
res = bh.bonded_lattice_analysis(net, dim=2)
m = res["modes"]
c11 = m["xx"]["relaxed_constant_Pa"]
c12 = (m["biaxial"]["relaxed_constant_Pa"] - 2 * c11) / 2
c66 = m["shear"]["relaxed_constant_Pa"]
closed = bh.square_lattice_closed_form(K_A, K_D)

# supercell ladder
ladder = {}
for sc in ((3, 3), (4, 4), (5, 5), (6, 6)):
    n = bh.square_lattice_bonds(1.0, sc, K_A, K_D)
    r = bh.bonded_lattice_analysis(n, dim=2)
    mm = r["modes"]
    c11s = mm["xx"]["relaxed_constant_Pa"]
    c12s = (mm["biaxial"]["relaxed_constant_Pa"] - 2 * c11s) / 2
    c66s = mm["shear"]["relaxed_constant_Pa"]
    ladder[f"{sc[0]}x{sc[1]}"] = {"c11": c11s, "c12": c12s, "c66": c66s}

# fd convergence
def _exact_energy(net, eps):
    vec = np.asarray(net["vectors"], dtype=float)
    stiff = np.asarray(net["stiffness"], dtype=float)
    vol = abs(float(np.linalg.det(net["cell"]))) * int(net["cells"])
    delta = vec + vec @ eps.T
    ext = np.linalg.norm(delta, axis=1) - np.linalg.norm(vec, axis=1)
    return float(0.5 * (stiff * ext**2).sum() / vol)

E11 = np.array([[1.0, 0.0], [0.0, 0.0]])
hs = [1e-2, 1e-3, 1e-4, 1e-5]
errs = []
for h in hs:
    zero = _exact_energy(net, np.zeros((2, 2)))
    c = (_exact_energy(net, E11 * h) - 2 * zero + _exact_energy(net, -E11 * h)) / (h * h)
    errs.append(abs(c - c11))
order = float(np.polyfit(np.log(hs), np.log(errs), 1)[0])

# --- fig 1: elastic constants ---
fig, ax = plt.subplots(figsize=(6, 4))
labels = ["C11", "C12", "C66"]
got = [c11, c12, c66]
ref = [closed["c11"], closed["c12"], closed["c66"]]
x = np.arange(3)
w = 0.35
ax.bar(x - w / 2, ref, w, label="closed form (Cauchy-Born)", color="#4C72B0")
ax.bar(x + w / 2, got, w, label="Born-Huang solver (relaxed)", color="#DD8452")
for i, (g, r) in enumerate(zip(got, ref)):
    ax.text(i + w / 2, g + 0.03, f"{g:.6f}", ha="center", fontsize=8)
    ax.text(i - w / 2, r + 0.03, f"{r:.6f}", ha="center", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("elastic constant (N/m, per unit thickness)")
ax.set_title("2-D square lattice: solver vs closed form\n(k_a=2, k_d=1, one atom per primitive cell)")
ax.legend()
ax.set_ylim(0, 3.6)
fig.tight_layout()
fig.savefig(OUT / "fig1_elastic_constants.png", dpi=150)
plt.close(fig)

# --- fig 2: fd convergence ---
fig, ax = plt.subplots(figsize=(6, 4))
ax.loglog(hs, errs, "o-", color="#4C72B0")
fit = np.exp(np.polyval(np.polyfit(np.log(hs), np.log(errs), 1), np.log(hs)))
ax.loglog(hs, fit, "--", color="#C44E52", label=f"fit slope = {order:.2f}")
ax.set_xlabel("strain step h")
ax.set_ylabel("|C11(h) - C11_exact|")
ax.set_title("Finite-difference convergence of C11\n(central 2nd difference, O(h$^2$))")
ax.legend()
ax.grid(True, which="both", ls=":", alpha=0.5)
fig.tight_layout()
fig.savefig(OUT / "fig2_fd_convergence.png", dpi=150)
plt.close(fig)

# --- fig 3: supercell invariance ---
fig, ax = plt.subplots(figsize=(6, 4))
sc_labels = list(ladder.keys())
for q, color in (("c11", "#4C72B0"), ("c12", "#DD8452"), ("c66", "#55A868")):
    vals = [ladder[k][q] for k in sc_labels]
    ax.plot(sc_labels, vals, "o-", color=color, label=q)
ax.set_xlabel("supercell size")
ax.set_ylabel("elastic constant (N/m)")
ax.set_title("Supercell-size invariance (bulk property)")
ax.legend()
ax.grid(True, ls=":", alpha=0.5)
fig.tight_layout()
fig.savefig(OUT / "fig3_supercell_invariance.png", dpi=150)
plt.close(fig)

print("figures written to", OUT)
print(f"order = {order:.4f}")
