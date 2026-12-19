#!/usr/bin/env python3
"""Run one granular-gas config and append to the convergence JSON (R3)."""
import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tensordem import granular_gas as gg

N = 1000
PACKING = N * math.pi * 0.25 / (1.0 / 0.001) ** 2
THEORY = gg.theory_collision_frequency(2, N / (1.0 / 0.001) ** 2, 1.0)
OUT = ROOT / "artifacts" / "DEM-GRANULAR-GAS-COLLISION-RATE" / "convergence.json"

steps = int(sys.argv[1])
kn = float(sys.argv[2])
seed = int(sys.argv[3])

cfg = gg.GasConfig(
    dim=2, n_particles=N, packing=PACKING, restitution=1.0,
    kn=kn, dt_per_contact=20.0, theta0=1.0, steps=steps,
    sample_every=100, stop_ratio=1e9, seed=seed, record_velocity=False,
)
r = gg.simulate_cooling(cfg)
nu = 2.0 * r.impacts[-1] / (N * r.times[-1])
rec = {"steps": steps, "kn": kn, "seed": seed,
       "t": float(r.times[-1]), "impacts": int(r.impacts[-1]),
       "nu": float(nu), "rel": float((nu - THEORY) / THEORY)}

data = {"theory_nu": THEORY, "points": []}
if OUT.exists():
    data = json.loads(OUT.read_text())
data["points"].append(rec)
OUT.write_text(json.dumps(data, indent=2))
print(f"steps={steps} kn={kn} seed={seed} nu={nu:.6f} rel={rec['rel']*100:+.2f}% imp={r.impacts[-1]} t={r.times[-1]:.1f}")
