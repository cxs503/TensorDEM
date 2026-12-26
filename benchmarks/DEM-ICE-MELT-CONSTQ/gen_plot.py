#!/usr/bin/env python3
"""
TensorDEM Benchmark: DEM-ICE-MELT-CONSTQ
Generate comparison plot for report.
"""
import numpy as np
import json
import os
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from TensorDEM.core.particle import Particle


def generate_plot():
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
    
    # Analytic solution
    t_analytic = np.linspace(0, total_time, 1000)
    R_analytic = (R0**3 - 3*Q*t_analytic/(4*np.pi*rho*L))**(1/3)
    # Clip to 0
    R_analytic = np.maximum(R_analytic, 0)
    
    # Simulation
    p = Particle(
        pid=0,
        x=0, y=0, z=0,
        radius=R0,
        density=rho,
        temperature=T_m,
        latent_heat=L,
        specific_heat=2100.0,
        melting_point=T_m
    )
    
    time_history = []
    radius_history = []
    
    steps = int(total_time / dt)
    
    for step in range(steps):
        p.add_heat(Q * dt)
        time_history.append(step * dt)
        radius_history.append(p.radius)
        if p.melted:
            break
    
    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(time_history, radius_history, 'b-', label='TensorDEM Simulation', linewidth=2)
    plt.plot(t_analytic, R_analytic, 'r--', label='Analytic Stefan Integral', linewidth=2)
    plt.axvline(x=t_probe, color='g', linestyle=':', label=f'Probe at t={t_probe}s')
    plt.xlabel('Time (s)')
    plt.ylabel('Radius (m)')
    plt.title('Ice Sphere Melting under Constant Heat Input (Q=100W)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Save plot
    fig_path = os.path.join(os.path.dirname(__file__), 'melting_curve.png')
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Plot saved to {fig_path}")
    return fig_path


if __name__ == "__main__":
    generate_plot()
