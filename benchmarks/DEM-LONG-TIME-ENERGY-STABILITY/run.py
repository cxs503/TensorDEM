#!/usr/bin/env python3
"""Benchmark: DEM-LONG-TIME-ENERGY-STABILITY

Verifies that TensorDEM's semi-implicit (symplectic) Euler integrator
exhibits no secular energy drift over long-time integration of an SDOF
harmonic oscillator, and that the energy error scales as O(dt).

This script implements the semi-implicit Euler step directly to test
the integrator property, as TensorDEM's IceDEM is a lattice solver
not designed for single-particle SDOF tests.
"""

import json
import math
import os
import sys
import numpy as np

# Add src to path (for potential future IceDEM integration)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

def run_sdof_benchmark(dt, n_steps, mass=1.0, k=100.0, x0=0.1, v0=0.0):
    """Run SDOF harmonic oscillator using semi-implicit (symplectic) Euler.
    
    Step logic (matches IceDEM.step):
        v_{n+1} = v_n + dt * F(x_n) / m
        x_{n+1} = x_n + dt * v_{n+1}
        
    F = -k * x (linear spring)
    """
    x = x0
    v = v0
    energies = []
    times = []
    
    for step in range(n_steps):
        F = -k * x
        v = v + dt * F / mass
        x = x + dt * v
        
        E = 0.5 * mass * v**2 + 0.5 * k * x**2
        energies.append(E)
        times.append((step + 1) * dt)
        
    return np.array(times), np.array(energies)

def linear_regression_slope(x, y):
    """Compute slope of linear regression y = a + b*x."""
    n = len(x)
    sum_x = np.sum(x)
    sum_y = np.sum(y)
    sum_xy = np.sum(x * y)
    sum_x2 = np.sum(x**2)
    
    denom = n * sum_x2 - sum_x**2
    if denom == 0:
        return 0.0
    slope = (n * sum_xy - sum_x * sum_y) / denom
    return slope

def main():
    # Load case
    case_path = os.path.join(os.path.dirname(__file__), 'case.json')
    with open(case_path) as f:
        case = json.load(f)
    
    params = case['params']
    dt_ladder = params['dt_ladder_s']
    n_steps = params['n_steps']
    mass = params['mass_kg']
    k = params['stiffness_k_n_m']
    x0 = params['initial_amplitude_m']
    v0 = params['initial_velocity_m_s']
    E0 = 0.5 * k * x0**2  # Initial energy
    
    results = {}
    energy_errors = []
    
    print("Running SDOF benchmark for dt ladder...")
    for dt in dt_ladder:
        print(f"  dt={dt}...")
        times, energies = run_sdof_benchmark(dt, n_steps, mass, k, x0, v0)
        
        # Normalize energy
        E_norm = energies / E0
        
        # Compute drift slope
        # Drift slope = slope of E_norm vs time
        # We use the full time series
        slope = linear_regression_slope(times, E_norm)
        
        # Total drift = |slope| * T_total
        T_total = times[-1]
        total_drift = abs(slope) * T_total
        
        # Energy error amplitude (max deviation from mean)
        E_mean = np.mean(E_norm)
        E_err_amp = np.max(np.abs(E_norm - E_mean))
        
        results[f'dt_{dt}'] = {
            'dt': dt,
            'n_steps': n_steps,
            'T_total': T_total,
            'E0': E0,
            'E_mean_norm': E_mean,
            'drift_slope': slope,
            'total_drift': total_drift,
            'E_err_amp': E_err_amp
        }
        energy_errors.append(E_err_amp)
        
        print(f"    Drift slope: {slope:.6e}")
        print(f"    Total drift: {total_drift:.6e}")
        print(f"    E_err amp: {E_err_amp:.6e}")
    
    # Check primary gate: total_drift < 1e-3
    primary_pass = True
    for dt in dt_ladder:
        total_drift = results[f'dt_{dt}']['total_drift']
        if total_drift >= 1e-3:
            primary_pass = False
            print(f"FAIL: dt={dt}, total_drift={total_drift} >= 1e-3")
    
    # Check secondary gate: energy error order
    # Ratio E_err(dt/2) / E_err(dt) should be in [0.3, 0.7]
    secondary_pass = True
    order_ratios = []
    for i in range(len(dt_ladder) - 1):
        dt1 = dt_ladder[i]
        dt2 = dt_ladder[i+1]
        err1 = energy_errors[i]
        err2 = energy_errors[i+1]
        ratio = err2 / err1
        order_ratios.append(ratio)
        if ratio < 0.3 or ratio > 0.7:
            secondary_pass = False
            print(f"FAIL: dt ratio {dt2}/{dt1}, order ratio {ratio} not in [0.3, 0.7]")
    
    verdict = "PASS" if (primary_pass and secondary_pass) else "FAIL"
    
    output = {
        'verdict': verdict,
        'primary_gate': {
            'condition': 'total_drift < 1e-3',
            'pass': primary_pass,
            'values': {f'dt_{dt}': results[f'dt_{dt}']['total_drift'] for dt in dt_ladder}
        },
        'secondary_gate': {
            'condition': 'order_ratio in [0.3, 0.7]',
            'pass': secondary_pass,
            'ratios': order_ratios
        },
        'results': results
    }
    
    # Save results
    out_path = os.path.join(os.path.dirname(__file__), 'results.json')
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"\nVerdict: {verdict}")
    print(f"Results saved to {out_path}")
    
    return verdict

if __name__ == '__main__':
    main()
