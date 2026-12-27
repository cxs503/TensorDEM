#!/usr/bin/env python3
"""Quick timing test for a single Froude point."""
import time, sys, json, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'benchmarks', 'DEM-ROTATING-DRUM-REGIME'))

from run_point import run_point

case = json.load(open(os.path.join(os.path.dirname(__file__), 'benchmarks', 'DEM-ROTATING-DRUM-REGIME', 'case.json')))

for fr in [0.005, 0.01, 0.03, 0.05, 0.1, 0.2, 0.5]:
    t0 = time.time()
    res = run_point(case, fr, 20261225)
    t1 = time.time()
    steps = res['steps']
    wall = res['wall_time_s']
    steps_per_sec = steps / wall if wall > 0 else 0
    print(f"Fr={fr}: {wall:.1f}s, steps={steps}, {steps_per_sec:.0f} steps/s, regime={res['regime_measured']}")
