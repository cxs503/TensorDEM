#!/usr/bin/env python3
"""Generate plots for DEM-LATTICE-ELASTICITY-2D benchmark report."""
from __future__ import annotations

import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Load results
results_path = Path("artifacts/DEM-LATTICE-ELASTICITY-2D/results.json")
with open(results_path) as f:
    results = json.load(f)

# Extract data
quantities = ['c11', 'c12', 'c66']
refs = [results['reference'][q] for q in quantities]
gots = [results['measured'][q] for q in quantities]
errors = [results['relative_errors'][q] for q in quantities]

# Create figure
fig, ax = plt.subplots(figsize=(10, 6))

x = np.arange(len(quantities))
width = 0.35

bars1 = ax.bar(x - width/2, refs, width, label='Reference', color='steelblue')
bars2 = ax.bar(x + width/2, gots, width, label='Measured', color='coral')

# Add error bars
ax.errorbar(x + width/2, gots, yerr=[e * g for e, g in zip(errors, gots)], 
            fmt='none', c='black', capsize=5, label='Relative Error')

ax.set_ylabel('Stiffness (N/m)', fontsize=12)
ax.set_title('DEM-LATTICE-ELASTICITY-2D: Measured vs Reference Stiffness Constants', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(quantities)
ax.legend()
ax.grid(axis='y', alpha=0.3)

# Add value labels on bars
for bar in bars1:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.2f}', ha='center', va='bottom', fontsize=10)
for bar in bars2:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.2f}', ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.savefig('artifacts/DEM-LATTICE-ELASTICITY-2D/stiffness_comparison.png', dpi=150)
plt.close()

print("Plot saved to artifacts/DEM-LATTICE-ELASTICITY-2D/stiffness_comparison.png")
