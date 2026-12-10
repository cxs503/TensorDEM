#!/usr/bin/env python3
"""Generate convergence plot for DEM-1D-WAVE-CHAIN-SPEED."""
import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
results_path = os.path.join(repo_root, "artifacts", "DEM-1D-WAVE-CHAIN-SPEED", "results.json")
with open(results_path, "r") as f:
    results = json.load(f)

c_ref = results["derived"]["c_ref_computed_m_per_s"]
sizes = []
speeds = []
for n_str in ["16", "32", "64", "128"]:
    sizes.append(int(n_str))
    speeds.append(results["sizes"][n_str]["measured_speed_m_per_s"])

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(sizes, speeds, 'o-', label='Measured c (crest velocity)', color='tab:blue')
ax.axhline(c_ref, color='tab:red', linestyle='--', label=f'Reference c = {c_ref:.2f} m/s')
ax.set_xlabel('Number of Particles (N)')
ax.set_ylabel('Measured Wave Speed (m/s)')
ax.set_title('DEM-1D-WAVE-CHAIN-SPEED: Convergence of Elastic Wave Speed')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()

out_path = os.path.join(repo_root, "artifacts", "DEM-1D-WAVE-CHAIN-SPEED", "wave_speed_convergence_r2.png")
fig.savefig(out_path, dpi=150)
print(f"Saved plot to {out_path}")
