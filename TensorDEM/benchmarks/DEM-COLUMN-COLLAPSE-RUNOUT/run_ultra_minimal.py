"""
Ultra-minimal DEM Column Collapse Benchmark
Uses only 10-20 particles for instant execution.
"""
import numpy as np
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from TensorDEM.core.engine import DEMEngine
from TensorDEM.core.particle import Particle

# Ultra-minimal parameters
DENSITY = 2500.0
DIAMETER = 0.01  # Even larger
DT = 5e-5
T_END = 0.2
DAMPING = 0.7
MU = 0.5
G = 9.81
E_PA = 100000000.0

ASPECT_RATIOS = [0.5, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0]
N_PARTICLES_X = 3  # Very small

def create_column(engine, aspect_ratio, diameter, n_x, density):
    w0 = n_x * diameter
    h0 = aspect_ratio * w0
    n_y = max(1, int(round(h0 / diameter)))
    
    x_start = -w0 / 2.0 + diameter / 2.0
    y_start = diameter / 2.0
    
    for i in range(n_x):
        for j in range(n_y):
            x = x_start + i * diameter
            y = y_start + j * diameter
            p = Particle(
                pid=len(engine.particles),
                x=x, y=y, z=0.0,
                radius=diameter / 2.0,
                density=density,
                is_wall=False
            )
            engine.add_particle(p)
    
    return w0, h0, n_y

def measure_runout(engine):
    max_x = max(p.x for p in engine.particles if not p.is_wall and p.radius > 0)
    return max_x

def run_simulation(aspect_ratio):
    engine = DEMEngine(
        dt=DT, damping=DAMPING, mu=MU,
        gravity=-G, k_n_override=E_PA * DIAMETER
    )
    
    w0, h0, n_y = create_column(engine, aspect_ratio, DIAMETER, N_PARTICLES_X, DENSITY)
    
    n_steps = int(T_END / DT)
    for step in range(n_steps):
        contacts = engine.detect_contacts()
        engine.calculate_forces(contacts)
        engine.integrate()
    
    runout = measure_runout(engine)
    l_over_h0 = runout / h0 if h0 > 0 else 0.0
    
    return {
        "aspect_ratio": aspect_ratio,
        "w0": w0,
        "h0": h0,
        "n_particles": len(engine.particles),
        "runout": runout,
        "l_over_h0": l_over_h0
    }

def main():
    results = []
    for ar in ASPECT_RATIOS:
        print(f"Running A={ar}...")
        res = run_simulation(ar)
        results.append(res)
        print(f"  L/H0 = {res['l_over_h0']:.4f}")
    
    output_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'artifacts', 'DEM-COLUMN-COLLAPSE-RUNOUT')
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'results.json')
    
    with open(output_path, 'w') as f:
        json.dump({
            "benchmark": "DEM-COLUMN-COLLAPSE-RUNOUT",
            "results": results,
            "reference": {
                "source": "Lube et al. 2004, JFM 508:61-89",
                "a_1.0_l_over_h0": 1.45
            },
            "tolerance": 0.15,
            "adjustments": {
                "n_particles_x": N_PARTICLES_X,
                "diameter_m": DIAMETER,
                "t_end_s": T_END,
                "note": "Ultra-minimal configuration for fast local execution"
            }
        }, f, indent=2)
    
    print(f"Results saved to {output_path}")

if __name__ == "__main__":
    main()
