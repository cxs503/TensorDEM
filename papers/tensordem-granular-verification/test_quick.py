#!/usr/bin/env python3
"""Quick test of unified verification."""
import sys, os, time, json, math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensordem.granular_gas import GasConfig, simulate_cooling, fit_haff_law, theory_cooling_coefficient

cfg = GasConfig(
    dim=2, n_particles=200, packing=0.05, restitution=0.90, kn=200.0,
    dt_per_contact=20.0, theta0=1.0, steps=50000, sample_every=200,
    stop_ratio=10.0, skin=0.25, rebuild=10, seed=20261112, record_velocity=True,
)
t0 = time.perf_counter()
run = simulate_cooling(cfg)
print(f"Ran {len(run.times)} steps in {time.perf_counter()-t0:.1f}s")
print(f"theta0={run.theta0_measured:.4f}, theta_end={run.theta[-1]:.4f}")
fit = run.fit
print(f"fit exponent={fit['exponent']:.4f}, R2={fit['r2']:.6f}")
