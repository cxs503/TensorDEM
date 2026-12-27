#!/usr/bin/env python3
import sys
sys.path.insert(0, 'src')

from tensordem.drum_flow.regimes import simulate_point, DrumConfig, omega_for_froude
from tensordem.drum_flow.kernel import make_drum_state
import numpy as np
import time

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
    rebuild_every=1000,  # Increased rebuild_every
)

fr = 0.005
omega = omega_for_froude(fr, cfg.radius, cfg.gravity)
print(f'omega: {omega}, period: {2*3.141592653589793/omega}')

state = make_drum_state(cfg, 0.3, omega, seed=20261225)
print(f'n_particles: {state.pos.shape[0]}')

# Run a few steps
t0 = time.time()
out = simulate_point(fill=0.3, fr=fr, cfg=cfg, revolutions=1000000000000000000.0, measure_last=0.0, settle_time=0.0, seed=20261225, sample_every=100)
t1 = time.time()
print(f'steps: {out["steps"]}')
print(f'time: {t1-t0}')
print(f'obs: {out["observables"]}')
