"""Run adhesive contact domain atlas benchmark.

Generates the applicability domain map and verification results.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from tensordem.adhesive_contact_domain import (
    generate_atlas,
    classify_regime,
    jkr_pull_off_force,
    dmt_pull_off_force,
    maugis_pull_off_force,
    tabor_parameter,
    reduced_modulus,
    reduced_radius,
    hertz_prefactor,
)

def generate_figures(results, output_dir):
    """Generate figures for the report."""
    os.makedirs(output_dir, exist_ok=True)
    
    mu_ts = [r.mu_t for r in results]
    errors_jkr = [r.error_jkr * 100 for r in results]
    errors_dmt = [r.error_dmt * 100 for r in results]
    errors_maugis = [r.error_maugis * 100 for r in results]
    regimes = [r.regime for r in results]
    
    # Figure 1: Applicability Domain Map
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    # Color code by regime
    colors = []
    for r in regimes:
        if r == 'JKR':
            colors.append('blue')
        elif r == 'DMT':
            colors.append('red')
        else:
            colors.append('orange')
    
    ax.scatter(mu_ts, errors_jkr, c=colors, s=50, alpha=0.7, label='JKR Error')
    ax.axhline(y=15, color='k', linestyle='--', alpha=0.5, label='15% Error Threshold')
    ax.axvline(x=0.1, color='g', linestyle=':', alpha=0.5, label='DMT/JKR Boundary')
    ax.axvline(x=5.0, color='g', linestyle=':', alpha=0.5)
    
    ax.set_xlabel('Tabor Parameter μ_T', fontsize=12)
    ax.set_ylabel('Relative Error vs JKR (%)', fontsize=12)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_title('Adhesive Contact Model Applicability Domain', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    fig.savefig(os.path.join(output_dir, 'applicability_domain.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    # Figure 2: Pull-off Force vs Tabor Parameter
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    f_pull_dem = [r.f_pull_dem for r in results]
    f_pull_jkr = [r.f_pull_jkr for r in results]
    f_pull_dmt = [r.f_pull_dmt for r in results]
    f_pull_maugis = [r.f_pull_maugis for r in results]
    
    ax.semilogx(mu_ts, np.abs(f_pull_dem), 'o-', label='DEM (JKR Kernel)', alpha=0.7)
    ax.semilogx(mu_ts, np.abs(f_pull_jkr), '--', label='JKR Analytical', alpha=0.7)
    ax.semilogx(mu_ts, np.abs(f_pull_dmt), '--', label='DMT Analytical', alpha=0.7)
    ax.semilogx(mu_ts, np.abs(f_pull_maugis), '-', label='Maugis Analytical', alpha=0.7)
    
    ax.set_xlabel('Tabor Parameter μ_T', fontsize=12)
    ax.set_ylabel('|Pull-off Force| (N)', fontsize=12)
    ax.set_title('Pull-off Force vs Tabor Parameter', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    fig.savefig(os.path.join(output_dir, 'pull_off_force.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    # Figure 3: Error vs Tabor Parameter
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    ax.semilogx(mu_ts, errors_jkr, 'o-', label='Error vs JKR', alpha=0.7)
    ax.semilogx(mu_ts, errors_dmt, 's-', label='Error vs DMT', alpha=0.7)
    ax.semilogx(mu_ts, errors_maugis, '^-', label='Error vs Maugis', alpha=0.7)
    
    ax.axhline(y=15, color='k', linestyle='--', alpha=0.5, label='15% Error Threshold')
    
    ax.set_xlabel('Tabor Parameter μ_T', fontsize=12)
    ax.set_ylabel('Relative Error (%)', fontsize=12)
    ax.set_title('Model Error vs Tabor Parameter', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    fig.savefig(os.path.join(output_dir, 'model_error.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

def main():
    """Run the benchmark and generate report."""
    output_dir = os.path.join(os.path.dirname(__file__), '..', 'artifacts', 'm34250')
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate atlas
    print("Generating applicability domain atlas...")
    results = generate_atlas(n_points=50, mu_t_range=(0.01, 100.0))
    
    # Generate figures
    print("Generating figures...")
    generate_figures(results, output_dir)
    
    # Compile results
    mean_errors_jkr = float(np.mean([r.error_jkr for r in results])) * 100
    mean_errors_dmt = float(np.mean([r.error_dmt for r in results])) * 100
    mean_errors_maugis = float(np.mean([r.error_maugis for r in results])) * 100
    
    max_errors_jkr = float(np.max([r.error_jkr for r in results])) * 100
    max_errors_dmt = float(np.max([r.error_dmt for r in results])) * 100
    max_errors_maugis = float(np.max([r.error_maugis for r in results])) * 100
    
    verdict_jkr_match = bool(mean_errors_jkr < 1.0)
    verdict_dmt_deviation = bool(mean_errors_dmt > 10.0)
    verdict_maugis_interpolation = bool(all(
        (r.f_pull_dmt <= r.f_pull_maugis <= r.f_pull_jkr) or 
        (r.f_pull_jkr <= r.f_pull_maugis <= r.f_pull_dmt)
        for r in results
    ))
    
    summary = {
        "n_points": len(results),
        "mu_t_range": [0.01, 100.0],
        "regime_counts": {
            "JKR": sum(1 for r in results if r.regime == 'JKR'),
            "DMT": sum(1 for r in results if r.regime == 'DMT'),
            "MAUGIS_TRANSITION": sum(1 for r in results if r.regime == 'MAUGIS_TRANSITION'),
        },
        "mean_errors": {
            "JKR": mean_errors_jkr,
            "DMT": mean_errors_dmt,
            "Maugis": mean_errors_maugis,
        },
        "max_errors": {
            "JKR": max_errors_jkr,
            "DMT": max_errors_dmt,
            "Maugis": max_errors_maugis,
        },
        "verdict": {
            "JKR_MATCH": verdict_jkr_match,
            "DMT_DEVIATION": verdict_dmt_deviation,
            "MAUGIS_INTERPOLATION": verdict_maugis_interpolation,
        }
    }
    
    # Save results
    with open(os.path.join(output_dir, 'results.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    
    print("Results saved to", os.path.join(output_dir, 'results.json'))
    print("Figures saved to", output_dir)
    print("Summary:", json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
