#!/usr/bin/env python3
"""Test Fr=0.1 with different dt values."""
import time, sys, os, json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'benchmarks', 'DEM-ROTATING-DRUM-REGIME'))

from run_point import run_point

case = json.load(open(os.path.join(os.path.dirname(__file__), 'benchmarks', 'DEM-ROTATING-DRUM-REGIME', 'case.json')))

for dt in [1e-5, 5e-6, 2e-6]:
    t0 = time.time()
    res = run_point(case, 0.1, 20261225, dt_override=dt)
    t1 = time.time()
    print(f"dt={dt}: {t1-t0:.1f}s, steps={res['steps']}, regime={res['regime_measured']}, "
          f"wall_vel={res['observables']['wall_velocity_ratio']:.3f}, "
          f"flight={res['observables']['upper_flight_fraction']:.3f}, "
          f"airborne={res['observables'].get('airborne_fraction', 0):.3f}")
