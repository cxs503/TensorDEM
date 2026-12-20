#!/usr/bin/env python
"""R2 quick probe: one point (mu_p=0.5, seed=6107) on the 390-particle box
(INVERSE geometry) to estimate runtime and confirm reachability.

Usage:
    PYTHONPATH=src python benchmarks/DEM-DIRECT-SHEAR-CALIB-V2/probe_r2.py
"""
import json
import os
import sys
import time

BENCHMARK_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(BENCHMARK_DIR, "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tensordem.shear_cell import (  # noqa: E402
    ShearCellCase,
    prepare_bed,
    simulate_shear_cell,
)

# 390-particle box (INVERSE geometry), no pre-consol, mu_p=0.5, sigma=4000 Pa
case = ShearCellCase(
    radius=0.005,
    density=2500.0,
    mu=0.5,
    mu_rolling=0.05,
    restitution=0.3,
    kn=100000.0,
    kt_ratio=0.5,
    box_width=0.08,
    box_depth=0.064,
    fill_height=0.08,
    packing_gap=0.02,
    jitter=0.01,
    dt=2.542e-05,
    seed=6107,
    settle_time=0.02,
    settle_v_tol=0.01,
    settle_max_time=0.8,
    settle_damping_time=0.0005,
    consol_time=0.04,
    normal_stress=4000.0,
    shear_velocity=0.05,
    shear_strain_target=1.0,
    wall_mu=0.0,
    floor_mu=0.55,
    platen_mu=0.55,
    sample_every=25,
    diagnostics=False,
    stationarity_tol=0.15,
    servo_plate_mass_frac=1.0,
    servo_damping_time=0.0005,
    servo_v_limit=0.5,
    servo_mode="bedref",
    tangential_damping_ratio=0.0,
    tangential_damping_match_normal=True,
    wall_spin_friction=False,
    sample_mode="block",
    stationarity_stop=True,
    shear_strain_max=1.5,
    stationarity_check_every=2000,
    pre_consol_stress=None,
)

t0 = time.time()
bed = prepare_bed(case)
t_bed = time.time() - t0
print("bed: n=%d steps=%d packing=%.4f top=%.4f m  (%.1f s)"
      % (bed["n_particles"], bed["steps"], bed["packing_fraction"],
         bed["bed_top"], t_bed), flush=True)

t1 = time.time()
out = simulate_shear_cell(case, bed=bed)
t_shear = time.time() - t1
print("shear: mu_macro=%.4f tau=%.1f Pa sigma=%.1f Pa drift=%.4f  (%.1f s)"
      % (out["mu_macro"], out["shear_stress"], out["normal_stress_measured"],
         out["shear_stress_drift_rel"], t_shear), flush=True)
print("stop: %s  strain_reached=%.4f  steps=%d"
      % (out["shear_stop_reason"], out["shear_strain_reached"],
         out["total_steps"]), flush=True)
print("TOTAL: %.1f s  (bed %.1f + shear %.1f)"
      % (time.time() - t0, t_bed, t_shear), flush=True)
print("ETA for 10 points (shared bed per seed): ~%.1f min"
      % ((t_bed * 2 + t_shear * 10) / 60.0), flush=True)
