#!/usr/bin/env python3
"""
Benchmark: DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP
Floating Ice Floe: Archimedes Freeboard vs Density-Ratio Sweep

Tests whether a rigid circular-disk ice floe settles at the correct
freeboard predicted by Archimedes' principle for various density ratios.

Physics:
  freeboard = (1 - rho_ice/rho_water) * thickness
  At rho_ratio = 0.9: freeboard = 0.1 * t = 0.02 m

Usage:
  PYTHONPATH=.. python benchmarks/DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP/run.py \
    --out artifacts/DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP/results.json
"""

import sys
import os
import json
import argparse
import numpy as np

# Add TensorDEM parent to path (so 'import TensorDEM' works)
tensor_dem_parent = os.path.join(os.path.dirname(__file__), '..', '..')
sys.path.insert(0, tensor_dem_parent)

from TensorDEM.core.engine import DEMEngine
from TensorDEM.models.floe_buoyancy import RigidHeaveFloe


def run_benchmark(case_file, out_file):
    """
    Run the full benchmark sweep.
    
    Args:
        case_file: path to case.json
        out_file: path to output results.json
    """
    # Load case parameters
    with open(case_file, 'r') as f:
        case = json.load(f)
    
    params = case['params']
    g = params['g']
    seed = params['seed']
    rho_water = params['rho_water']
    R = 1.0  # disk radius (m)
    t = 0.2  # disk thickness (m)
    n_particles = params['n_particles']
    density_ratios = params['density_ratio_sweep']
    tol = case['tolerance']['rel_tol']
    
    results = {
        'benchmark_code': case['code'],
        'benchmark_title': case['title'],
        'parameters': params,
        'tolerance': case['tolerance'],
        'results': []
    }
    
    print(f"Running benchmark: {case['code']}")
    print(f"  R={R} m, t={t} m, n_particles={n_particles}")
    print(f"  rho_water={rho_water} kg/m^3")
    print(f"  Density ratios: {density_ratios}")
    print(f"  Tolerance: {tol*100}%")
    print()
    
    for rho_ratio in density_ratios:
        rho_ice = rho_ratio * rho_water
        
        # Expected freeboard from Archimedes
        expected_freeboard_fraction = 1.0 - rho_ratio
        expected_freeboard = expected_freeboard_fraction * t
        
        print(f"Density ratio: {rho_ratio:.2f} (rho_ice={rho_ice:.1f} kg/m^3)")
        print(f"  Expected freeboard fraction: {expected_freeboard_fraction:.4f}")
        print(f"  Expected freeboard: {expected_freeboard:.4f} m")
        
        # Create engine
        engine = DEMEngine(
            dt=1e-5,
            damping=0.5,
            gravity=-g,
            k_n_override=1e8,
            mu=0.5
        )
        
        # Create floe
        floe = RigidHeaveFloe(
            engine=engine,
            R=R,
            h=t,
            density=rho_ice,
            water_density=rho_water,
            water_level=0.0,
            particle_radius=0.02
        )
        
        # Bisection to find equilibrium
        # y_com range: from fully submerged (-t/2) to fully above (t/2)
        # At y_com = -t/2, floe is fully submerged, net_force > 0 (upward)
        # At y_com = t/2, floe is fully above water, net_force < 0 (downward)
        y_low = -t  # fully submerged (net_force > 0)
        y_high = t  # fully above water (net_force < 0)
        
        for iteration in range(50):
            y_mid = (y_low + y_high) / 2
            
            # Place floe at y_mid
            floe.place(y_mid)
            
            # Calculate net force
            net_force = floe.net_force(y_mid)
            
            # Check convergence
            if abs(net_force) / (floe.total_mass * g) < 1e-6:
                break
            
            # Bisection: net_force is a decreasing function of y_com
            # If net_force > 0 (upward), root is in [y_mid, y_high], so y_low = y_mid
            # If net_force < 0 (downward), root is in [y_low, y_mid], so y_high = y_mid
            if net_force > 0:
                y_low = y_mid
            else:
                y_high = y_mid
        
        # Final position
        final_y = (y_low + y_high) / 2
        floe.place(final_y)
        
        # Calculate final freeboard
        # Freeboard = top of floe - water level
        # For a rigid body, top = y_com + h/2
        final_freeboard = final_y + t/2 - 0.0  # water_level = 0
        final_freeboard_fraction = final_freeboard / t
        
        # Calculate error
        rel_error = abs(final_freeboard_fraction - expected_freeboard_fraction) / expected_freeboard_fraction
        
        # Check pass/fail
        passed = rel_error <= tol
        
        result = {
            'density_ratio': rho_ratio,
            'rho_ice': rho_ice,
            'expected_freeboard_fraction': expected_freeboard_fraction,
            'expected_freeboard': expected_freeboard,
            'got_freeboard_fraction': final_freeboard_fraction,
            'got_freeboard': final_freeboard,
            'rel_error': rel_error,
            'passed': passed
        }
        
        results['results'].append(result)
        
        status = "PASS" if passed else "FAIL"
        print(f"  Got freeboard fraction: {final_freeboard_fraction:.4f}")
        print(f"  Relative error: {rel_error*100:.2f}%")
        print(f"  Status: {status}")
        print()
    
    # Overall verdict
    all_passed = all(r['passed'] for r in results['results'])
    verdict = "PASS" if all_passed else "FAIL"
    
    results['verdict'] = verdict
    results['repro_cmd'] = f"PYTHONPATH=.. python benchmarks/DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP/run.py --out {out_file}"
    
    # Write results
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    with open(out_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Overall verdict: {verdict}")
    print(f"Results written to: {out_file}")
    
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='DEM Ice Floe Freeboard Benchmark')
    parser.add_argument('--out', type=str, default='artifacts/DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP/results.json',
                        help='Output results file')
    args = parser.parse_args()
    
    case_file = os.path.join(os.path.dirname(__file__), 'case.json')
    run_benchmark(case_file, args.out)
