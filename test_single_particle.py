#!/usr/bin/env python3
"""Debug: test wall contact with a single particle."""
import time, sys, os, numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from tensordem.drum_flow.kernel import DrumConfig, run_drum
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

fr = 0.1
omega = omega_for_froude(fr, cfg.radius, cfg.gravity)
print(f"omega={omega:.4f} rad/s")

# Create a single particle at the bottom of the drum
pos = np.array([[0.0, -cfg.radius + cfg.particle_radius + 1e-6]])
vel = np.zeros((1, 2))
spin = np.zeros(1)

from tensordem.drum_flow.kernel import DrumState
state = DrumState(pos=pos, vel=vel, spin=spin, omega=omega, config=cfg)

# Run 100 steps
t0 = time.time()
out = run_drum(state, revolutions=0.0007, measure_last=0.0, settle_time=0.0, sample_every=100)
t1 = time.time()

print(f"steps={out['steps']}, time={t1-t0:.2f}s")

# Check particle position
pos_final = out['snapshot']['pos']
vel_final = out['snapshot']['vel']

print(f"Initial position: {pos[0]}")
print(f"Final position: {pos_final[0]}")
print(f"Final velocity: {vel_final[0]}")

# Check if the particle was lifted
dist = np.sqrt(np.sum(pos_final**2, axis=1))
print(f"Initial distance from center: {np.sqrt(np.sum(pos[0]**2)):.6f} m")
print(f"Final distance from center: {dist[0]:.6f} m")
print(f"Drum radius: {cfg.radius:.6f} m")
print(f"Particle radius: {cfg.particle_radius:.6f} m")
