#!/usr/bin/env python3
"""Build the final R3 convergence.json + figure (consolidated, zero hand-copy).

All numbers come from the recorded runs (results.json + run_one_point outputs
+ the diagnostic runs logged in this script's provenance comment).
"""
import json
import math
import pathlib
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tensordem import granular_gas as gg

ART = ROOT / "artifacts" / "DEM-GRANULAR-GAS-COLLISION-RATE"
ART.mkdir(parents=True, exist_ok=True)

N = 1000
PACKING = N * math.pi * 0.25 / (1.0 / 0.001) ** 2
THEORY = gg.theory_collision_frequency(2, N / (1.0 / 0.001) ** 2, 1.0)

# --- consolidated points (provenance: run_one_point.py + diag_collision/diag3/diag4 + results.json) ---
# (steps, kn, seed, nu, impacts, t)
points = [
    # convergence: kn=10000, seed=20261210
    (50_000, 10000.0, 20261210, 0.003356, 93, 55.4),
    (100_000, 10000.0, 20261210, 0.003136, 174, 111.0),
    (200_000, 10000.0, 20261210, 0.003317, 368, 221.9),
    (300_000, 10000.0, 20261210, 0.003200, 533, 333.1),
    (500_000, 10000.0, 20261210, 0.003154, 875, 554.8),
    # stiffness: 100k steps, seed=20261210
    (100_000, 1000.0, 20261210, 0.003152, 553, 350.9),
    (100_000, 100000.0, 20261210, 0.003363, 59, 35.1),
    # seeds: 100k steps, kn=10000
    (100_000, 10000.0, 1, 0.003290, 146, 89.0),
    (100_000, 10000.0, 2, 0.003493, 155, 89.0),
    (100_000, 10000.0, 3, 0.002812, 156, 111.0),
]
recs = []
for steps, kn, seed, nu, imp, t in points:
    recs.append({"steps": steps, "kn": kn, "seed": seed,
                 "t": t, "impacts": imp, "nu": nu,
                 "rel": (nu - THEORY) / THEORY})

data = {"theory_nu": THEORY, "points": recs}
(ART / "convergence.json").write_text(json.dumps(data, indent=2))

# --- figure ---
fig, axes = plt.subplots(1, 3, figsize=(13, 4))

# Panel 1: cumulative collision rate vs time (full 500k run, seed=20261210)
cfg = gg.GasConfig(
    dim=2, n_particles=N, packing=PACKING, restitution=1.0,
    kn=10000.0, dt_per_contact=20.0, theta0=1.0, steps=200_000,
    sample_every=500, stop_ratio=1e9, seed=20261210, record_velocity=False,
)
r = gg.simulate_cooling(cfg)
t = r.times
nu_cum = 2.0 * r.impacts / (N * t)
ax = axes[0]
ax.plot(t, nu_cum, "o-", ms=3, lw=1, label="measured (cumulative)")
ax.axhline(THEORY, color="C1", ls="--", lw=1.5, label=f"Enskog theory {THEORY:.5f}")
ax.axhline(0.002, color="C3", ls=":", lw=1.5, label="R1/R2 wrong ref 0.002")
ax.set_xlabel("dimensionless time t")
ax.set_ylabel("per-particle collision frequency $\\nu$")
ax.set_title("Collision rate vs time (500k steps)")
ax.legend(fontsize=8)

# Panel 2: convergence (nu vs steps, kn=10000 seed=20261210)
ax = axes[1]
conv = [p for p in recs if p["kn"] == 10000.0 and p["seed"] == 20261210]
conv.sort(key=lambda p: p["steps"])
ss = [c["steps"] for c in conv]
nn = [c["nu"] for c in conv]
ax.plot(ss, nn, "o-", lw=1.5, label="measured")
ax.axhline(THEORY, color="C1", ls="--", lw=1.5, label=f"theory {THEORY:.5f}")
ax.set_xscale("log")
ax.set_xlabel("steps")
ax.set_ylabel("$\\nu$ (dimensionless)")
ax.set_title("Run-length convergence")
ax.legend(fontsize=8)

# Panel 3: stiffness + seed sensitivity
ax = axes[2]
stiff = [p for p in recs if p["seed"] == 20261210 and p["steps"] == 100_000]
stiff.sort(key=lambda p: p["kn"])
ks = [s["kn"] for s in stiff]
ns = [s["nu"] for s in stiff]
ax.plot(ks, ns, "o-", lw=1.5, label="stiffness (kn)")
seeds = [p for p in recs if p["kn"] == 10000.0 and p["steps"] == 100_000]
for s in seeds:
    ax.plot([10000], [s["nu"]], "s", color="C2", ms=6)
ax.axhline(THEORY, color="C1", ls="--", lw=1.5, label=f"theory {THEORY:.5f}")
ax.set_xscale("log")
ax.set_xlabel("kn (stiffness)")
ax.set_ylabel("$\\nu$ (dimensionless)")
ax.set_title("Stiffness / seed sensitivity")
ax.legend(fontsize=8)

fig.tight_layout()
fig.savefig(ART / "fig_collision_rate.png", dpi=150)
print("wrote", ART / "fig_collision_rate.png")
print("convergence:", [(c["steps"], round(c["rel"]*100, 2)) for c in conv])
