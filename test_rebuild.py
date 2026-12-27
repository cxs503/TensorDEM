#!/usr/bin/env python3
"""Test Fr=0.1 with rebuild_every=100."""
import time, sys, os, json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from tensordem.drum_flow.kernel import DrumConfig, make_drum_state, run_drum
from tensordem.drum_flow.regimes import omega_for_froude, classify_measured, MEASURED_REGIME_THRESHOLDS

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
    rebuild_every=100,  # Increased from 10
)

fr = 0.1
omega = omega_for_froude(fr, cfg.radius, cfg.gravity)
print(f"omega={omega:.4f} rad/s, period={2*3.141592653589793/omega:.2f} s")

state = make_drum_state(cfg, 0.3, omega, seed=20261225)
print(f"n_particles={state.pos.shape[0]}")

# Run 2 revolutions
t0 = time.time()
out = run_drum(state, revolutions=2.0, measure_last=1.0, settle_time=1.0, sample_every=200)
t1 = time.time()

print(f"steps={out['steps']}, time={t1-t0:.1f}s, steps/s={out['steps']/(t1-t0):.0f}")
print(f"regime_froude={out['regime_froude']}, regime_kinematic={out['regime_kinematic']}")
print(f"wall_velocity_ratio={out['mean']['wall_velocity_ratio']:.3f}")
print(f"upper_flight_fraction={out.get('flight_upper_fraction', 0):.3f}")
