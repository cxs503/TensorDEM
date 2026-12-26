#!/usr/bin/env python3
"""
TensorDEM Benchmark: DEM-ICE-MELT-CONSTQ
Ice Sphere Melting under Constant Heat Input.
Validates phase_change.py melting path (radius-from-mass bookkeeping)
against the closed-form Stefan integral solution.
"""
import numpy as np
import json
import os
import sys

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from TensorDEM.core.particle import Particle


def run_melting_benchmark():
    # Load case
    case_path = os.path.join(os.path.dirname(__file__), 'case.json')
    with open(case_path) as f:
        case = json.load(f)
    
    params = case['params']
    R0 = params['R0']
    Q = params['Q_W']
    rho = params['rho_ice']
    L = params['latent_heat']
    T_m = params['melting_point']
    dt = params['dt']
    total_time = params['total_time']
    t_probe = params['probe_time']
    
    # Create particle
    p = Particle(
        pid=0,
        x=0, y=0, z=0,
        radius=R0,
        density=rho,
        temperature=T_m,  # Start at melting point
        latent_heat=L,
        specific_heat=2100.0,
        melting_point=T_m
    )
    
    # Record history
    time_history = []
    radius_history = []
    t_probe_val = None
    
    steps = int(total_time / dt)
    t_probe_step = int(t_probe / dt)
    
    for step in range(steps):
        # Inject constant heat Q (Watts) -> Energy = Q * dt (Joules)
        p.add_heat(Q * dt)
        
        time_history.append(step * dt)
        radius_history.append(p.radius)
        
        if step == t_probe_step:
            t_probe_val = p.radius
        
        if p.melted:
            break
    
    # Analytic solution
    # R(t) = (R0^3 - 3*Q*t/(4*pi*rho*L))^(1/3)
    # t_melt = 4*pi*rho*L*R0^3 / (3*Q)
    analytic_R50 = (R0**3 - 3*Q*t_probe/(4*np.pi*rho*L))**(1/3)
    analytic_t_melt = 4*np.pi*rho*L*R0**3 / (3*Q)
    
    # Results
    results = {
        "R_at_t50_sim": t_probe_val,
        "R_at_t50_analytic": analytic_R50,
        "t_melt_sim": time_history[-1] if p.melted else None,
        "t_melt_analytic": analytic_t_melt,
        "rel_error_R50": abs(t_probe_val - analytic_R50) / analytic_R50,
        "rel_error_t_melt": abs(time_history[-1] - analytic_t_melt) / analytic_t_melt if p.melted else None
    }
    
    # Save results
    out_path = os.path.join(os.path.dirname(__file__), 'results.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run_melting_benchmark()
