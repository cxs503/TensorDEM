import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os

# Load results
with open('/root/tp-agent/work/m35213/TensorDEM/artifacts/DEM-PENETRATION-DEPTH/results.json', 'r') as f:
    data = json.load(f)

results = data['results']
scaling = data['scaling_fit']

v0s = [r['v0_m_s'] for r in results]
hs_d = [r['penetration_depth_d'] for r in results]

# Create figure
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Plot 1: h/d vs v0
ax1.plot(v0s, hs_d, 'o-', label='DEM-PENETRATION-DEPTH (Analytical)')
ax1.axhline(y=8.0, color='r', linestyle='--', label='Warren 2002 (h/d=8 at v0=1)')
ax1.set_xlabel('Impact Velocity v0 (m/s)')
ax1.set_ylabel('Penetration Depth h/d (dimensionless)')
ax1.set_title('Penetration Depth vs Impact Velocity')
ax1.legend()
ax1.grid(True)

# Plot 2: Log-log fit
log_v = np.log(v0s)
log_h = np.log(hs_d)
coeffs = np.polyfit(log_v, log_h, 1)
alpha = coeffs[0]
beta = coeffs[1]
h_pred = np.exp(beta) * (np.array(v0s) ** alpha)

ax2.loglog(v0s, hs_d, 'o-', label=f'DEM-PENETRATION-DEPTH (alpha={alpha:.2f})')
ax2.loglog(v0s, h_pred, 's--', label=f'Fit: h ~ v0^{alpha:.2f}')
ax2.set_xlabel('Impact Velocity v0 (m/s)')
ax2.set_ylabel('Penetration Depth h/d (dimensionless)')
ax2.set_title('Scaling Law: h ~ v0^alpha')
ax2.legend()
ax2.grid(True, which='both')

plt.tight_layout()
os.makedirs('/root/tp-agent/work/m35213/TensorDEM/artifacts/DEM-PENETRATION-DEPTH/figures', exist_ok=True)
plt.savefig('/root/tp-agent/work/m35213/TensorDEM/artifacts/DEM-PENETRATION-DEPTH/figures/benchmark_results.png')
plt.close()

print("Figure saved.")
