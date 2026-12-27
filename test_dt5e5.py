#!/usr/bin/env python3
"""Test Fr=0.1 with dt=5e-5 for 10000 steps."""
import time, sys, os, numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from tensordem.drum_flow.kernel import DrumConfig, make_drum_state, run_drum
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
    dt=5e-5,  # Increased from 1e-5
    skin=0.0015,
    rebuild_every=100,
)

fr = 0.1
omega = omega_for_froude(fr, cfg.radius, cfg.gravity)
print(f"omega={omega:.4f} rad/s, period={2*3.141592653589793/omega:.2f} s")

state = make_drum_state(cfg, 0.3, omega, seed=20261225)
print(f"n_particles={state.pos.shape[0]}")

# Run 10000 steps (0.5 s, ~35% of revolution)
t0 = time.time()
out = run_drum(state, revolutions=0.35, measure_last=0.0, settle_time=0.0, sample_every=10000)
t1 = time.time()

print(f"steps={out['steps']}, time={t1-t0:.2f}s, steps/s={out['steps']/(t1-t0):.0f}")

# Check particle positions
pos = out['snapshot']['pos']
vel = out['snapshot']['vel']

# Check particle heights
print(f"Mean particle height: {np.mean(pos[:, 1]):.4f} m")
print(f"Max particle height: {np.max(pos[:, 1]):.4f} m")
print(f"Min particle height: {np.min(pos[:, 1]):.4f} m")

# Check how many particles are above y=0
above_zero = pos[:, 1] > 0
print(f"Particles above y=0: {above_zero.sum()} / {len(pos)}")

# Check particle speeds
print(f"Mean particle speed: {np.mean(np.sqrt(np.sum(vel**2, axis=1))):.4f} m/s")
print(f"Max particle speed: {np.max(np.sqrt(np.sum(vel**2, axis=1))):.4f} m/s")
