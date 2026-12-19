#!/usr/bin/env python3
"""R3 convergence/sensitivity + figure for DEM-GRANULAR-GAS-COLLISION-RATE.

Produces:
  - artifacts/DEM-GRANULAR-GAS-COLLISION-RATE/convergence.json  (zero hand-copy)
  - artifacts/DEM-GRANULAR-GAS-COLLISION-RATE/fig_collision_rate.png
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

OUT = ROOT / "artifacts" / "DEM-GRANULAR-GAS-COLLISION-RATE"
OUT.mkdir(parents=True, exist_ok=True)

N = 1000
PACKING = N * math.pi * 0.25 / (1.0 / 0.001) ** 2
THEORY = gg.theory_collision_frequency(2, N / (1.0 / 0.001) ** 2, 1.0)


def run_one(steps, kn, seed, dtpc=20):
    cfg = gg.GasConfig(
        dim=2, n_particles=N, packing=PACKING, restitution=1.0,
        kn=kn, dt_per_contact=dtpc, theta0=1.0, steps=steps,
        sample_every=100, stop_ratio=1e9, seed=seed, record_velocity=False,
    )
    r = gg.simulate_cooling(cfg)
    nu = 2.0 * r.impacts[-1] / (N * r.times[-1])
    return {"steps": steps, "kn": kn, "seed": seed,
            "t": float(r.times[-1]), "impacts": int(r.impacts[-1]),
            "nu": float(nu), "rel": float((nu - THEORY) / THEORY)}


# --- convergence: run length at fixed kn=10000, seed=20261210 ---
conv = [run_one(s, 10000.0, 20261210) for s in (50_000, 100_000, 200_000, 500_000)]

# --- stiffness: kn sweep at fixed steps=100k, seed=20261210 ---
stiff = [run_one(100_000, k, 20261210) for k in (1000.0, 10000.0, 100000.0)]

# --- seed: 3 seeds at kn=10000, steps=100k ---
seeds = [run_one(100_000, 10000.0, s) for s in (1, 2, 3)]

data = {
    "theory_nu": THEORY,
    "convergence": conv,
    "stiffness": stiff,
    "seeds": seeds,
}
(OUT / "convergence.json").write_text(json.dumps(data, indent=2))

# --- figure ---
fig, axes = plt.subplots(1, 3, figsize=(13, 4))

# Panel 1: cumulative collision rate vs time (full 500k run, seed=20261210)
cfg = gg.GasConfig(
    dim=2, n_particles=N, packing=PACKING, restitution=1.0,
    kn=10000.0, dt_per_contact=20.0, theta0=1.0, steps=500_000,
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

# Panel 2: convergence (nu vs steps)
ax = axes[1]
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
ks = [s["kn"] for s in stiff]
ns = [s["nu"] for s in stiff]
ax.plot(ks, ns, "o-", lw=1.5, label="stiffness (kn)")
for s in seeds:
    ax.plot([10000], [s["nu"]], "s", color="C2", ms=6)
ax.axhline(THEORY, color="C1", ls="--", lw=1.5, label=f"theory {THEORY:.5f}")
ax.set_xscale("log")
ax.set_xlabel("kn (stiffness)")
ax.set_ylabel("$\\nu$ (dimensionless)")
ax.set_title("Stiffness / seed sensitivity")
ax.legend(fontsize=8)

fig.tight_layout()
fig.savefig(OUT / "fig_collision_rate.png", dpi=150)
print("wrote", OUT / "fig_collision_rate.png")
print("convergence:", [(c["steps"], round(c["rel"]*100, 2)) for c in conv])
print("stiffness:", [(s["kn"], round(s["rel"]*100, 2)) for s in stiff])
print("seeds:", [(s["seed"], round(s["rel"]*100, 2)) for s in seeds])
