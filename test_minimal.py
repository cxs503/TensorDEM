#!/usr/bin/env python3
"""Minimal test: run 100 steps and check timing."""
import time, sys, os, math

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from tensordem.drum_flow.kernel import DrumConfig, make_drum_state
from tensordem.drum_flow.regimes import omega_for_froude

cfg = DrumConfig(
    radius=0.05,
    particle_radius=0.0005,
    density=2500.0,
    thickness=0.02,
    kn=2.0 * 1e8 * 0.0005 / (1.0 - 0.3 ** 2),
    kt_ratio=0.3,
    restitution=0.5,
    mu=0.5,
    mu_wall=0.5,
    mu_rolling=0.15,
    c_rolling=0.02,
    gravity=9.81,
    dt=1e-5,
    skin=0.0015,
    rebuild_every=10,
)

fr = 0.005
omega = omega_for_froude(fr, cfg.radius, cfg.gravity)
print(f"omega={omega:.4f} rad/s, period={2*math.pi/omega:.2f} s")

state = make_drum_state(cfg, 0.3, omega, seed=20261225)
print(f"n_particles={state.pos.shape[0]}")

# Run just 100 steps
t0 = time.time()
from tensordem.drum_flow.kernel import run_drum
out = run_drum(state, revolutions=0.0001, measure_last=0.0, settle_time=0.0, sample_every=100)
t1 = time.time()
print(f"100 steps: {t1-t0:.2f}s")
print(f"steps={out['steps']}")
