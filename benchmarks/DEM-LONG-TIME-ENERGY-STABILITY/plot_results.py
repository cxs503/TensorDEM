#!/usr/bin/env python3
"""Generate plots for DEM-LONG-TIME-ENERGY-STABILITY benchmark."""

import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    results_path = os.path.join(os.path.dirname(__file__), 'results.json')
    with open(results_path) as f:
        data = json.load(f)
    
    results = data['results']
    dt_ladder = [0.01, 0.005, 0.0025]
    
    # Re-run to get time series for plotting
    # (In a real scenario, we'd save the time series, but for now we re-run)
    # We'll just use the summary stats for the plots.
    
    # Plot 1: Energy vs Time (normalized)
    fig, ax = plt.subplots(figsize=(10, 6))
    for dt in dt_ladder:
        key = f'dt_{dt}'
        # We need the time series. Let's re-run quickly.
        # Actually, we can just plot the summary stats.
        pass
    
    # Since we don't have the time series saved, we'll re-run the simulation for plotting.
    # This is a bit inefficient but fine for a benchmark.
    
    def run_sdof_benchmark(dt, n_steps, mass=1.0, k=100.0, x0=0.1, v0=0.0):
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
    
    E0 = 0.5 * 100.0 * 0.1**2
    
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    for dt in dt_ladder:
        times, energies = run_sdof_benchmark(dt, 100000, 1.0, 100.0, 0.1, 0.0)
        E_norm = energies / E0
        ax1.plot(times, E_norm, label=f'dt={dt}', alpha=0.7)
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Normalized Energy E/E0')
    ax1.set_title('SDOF Harmonic Oscillator: Energy vs Time')
    ax1.legend()
    ax1.grid(True)
    fig1.savefig(os.path.join(os.path.dirname(__file__), 'energy_vs_time.png'))
    plt.close(fig1)
    
    # Plot 2: Energy Error Amplitude vs dt (log-log)
    fig2, ax2 = plt.subplots(figsize=(8, 6))
    dt_vals = np.array(dt_ladder)
    err_amps = np.array([results[f'dt_{dt}']['E_err_amp'] for dt in dt_ladder])
    ax2.loglog(dt_vals, err_amps, 'o-', label='E_err_amp')
    # Reference line for O(dt)
    ref_dt = dt_vals[0]
    ref_err = err_amps[0]
    ax2.loglog(dt_vals, ref_err * (dt_vals / ref_dt), '--', label='O(dt) reference')
    ax2.set_xlabel('dt (s)')
    ax2.set_ylabel('Energy Error Amplitude')
    ax2.set_title('Energy Error Convergence')
    ax2.legend()
    ax2.grid(True)
    fig2.savefig(os.path.join(os.path.dirname(__file__), 'energy_error_convergence.png'))
    plt.close(fig2)
    
    # Plot 3: Total Drift vs dt
    fig3, ax3 = plt.subplots(figsize=(8, 6))
    total_drifts = np.array([results[f'dt_{dt}']['total_drift'] for dt in dt_ladder])
    ax3.semilogy(dt_vals, total_drifts, 's-', label='Total Drift')
    ax3.axhline(y=1e-3, color='r', linestyle='--', label='Gate (1e-3)')
    ax3.set_xlabel('dt (s)')
    ax3.set_ylabel('Total Energy Drift |slope| * T_total')
    ax3.set_title('Total Energy Drift vs dt')
    ax3.legend()
    ax3.grid(True)
    fig3.savefig(os.path.join(os.path.dirname(__file__), 'total_drift_vs_dt.png'))
    plt.close(fig3)
    
    print("Plots saved.")

if __name__ == '__main__':
    main()
