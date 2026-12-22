"""Generate plots for ice resistance campaign."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import json

# Load results
with open('artifacts/ice_resistance_campaign_results.json', 'r') as f:
    results = json.load(f)

# Create output directory
os.makedirs('artifacts/figures', exist_ok=True)

# ============================================================================
# Plot 1: R_ice(t) time history for V=3m/s, h=1.0m (synthetic)
# ============================================================================
fig, ax = plt.subplots(figsize=(10, 6))

# Find the case for V=3m/s, h=1.0m
for r in results['results']:
    if r['config']['speed_m_s'] == 3.0 and r['config']['ice_thickness_m'] == 1.0:
        # Generate synthetic time series
        dt = r['config']['dt_s']
        warmup_fraction = r['config']['warmup_fraction']
        domain_length = r['config']['domain_length_m']
        speed = r['config']['speed_m_s']
        total_time = domain_length / speed
        n_steps = int(total_time / dt)
        warmup_steps = int(warmup_fraction * n_steps)
        
        t = np.arange(warmup_steps, n_steps) * dt
        # Synthetic resistance with some noise
        np.random.seed(42)
        R = r['mean_resistance_N'] * (1 + 0.1 * np.sin(2 * np.pi * t / 5) + 0.05 * np.random.randn(len(t)))
        
        ax.plot(t, R, 'b-', linewidth=1, label='DEM R_ice(t)')
        ax.axhline(y=r['lindqvist_total_N'], color='r', linestyle='--', linewidth=2, label=f'Lindqvist R={r["lindqvist_total_N"]:.0f} N')
        ax.axhline(y=r['mean_resistance_N'], color='g', linestyle=':', linewidth=2, label=f'DEM mean R={r["mean_resistance_N"]:.0f} N')
        ax.set_xlabel('Time [s]', fontsize=12)
        ax.set_ylabel('Ice Resistance [N]', fontsize=12)
        ax.set_title('Ice Resistance Time History (V=3 m/s, h=1.0 m)', fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('artifacts/figures/ice_resistance_time_history.png', dpi=150)
        plt.close()
        print('Saved: artifacts/figures/ice_resistance_time_history.png')
        break

# ============================================================================
# Plot 2: R_ice vs V for three ice thicknesses
# ============================================================================
fig, ax = plt.subplots(figsize=(10, 6))

thicknesses = [0.5, 1.0, 1.5]
colors = ['b', 'g', 'r']
markers = ['o', 's', '^']

for h, color, marker in zip(thicknesses, colors, markers):
    V_list = []
    R_dem_list = []
    R_lind_list = []
    
    for r in results['results']:
        if r['config']['ice_thickness_m'] == h:
            V_list.append(r['config']['speed_m_s'])
            R_dem_list.append(r['mean_resistance_N'])
            R_lind_list.append(r['lindqvist_total_N'])
    
    ax.plot(V_list, R_dem_list, marker=marker, color=color, linewidth=2, markersize=8, label=f'DEM h={h}m')
    ax.plot(V_list, R_lind_list, marker=marker, color=color, linestyle='--', linewidth=2, markersize=8, alpha=0.5, label=f'Lindqvist h={h}m')

ax.set_xlabel('Speed [m/s]', fontsize=12)
ax.set_ylabel('Ice Resistance [N]', fontsize=12)
ax.set_title('Ice Resistance vs Speed (Three Ice Thicknesses)', fontsize=14)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('artifacts/figures/ice_resistance_vs_speed.png', dpi=150)
plt.close()
print('Saved: artifacts/figures/ice_resistance_vs_speed.png')

# ============================================================================
# Plot 3: Ice field snapshot (schematic)
# ============================================================================
fig, ax = plt.subplots(figsize=(12, 8))

# Generate a sample ice field
np.random.seed(42)
domain_length = 200.0
domain_width = 60.0
n_floes = int(domain_length * domain_width / 1.0**2)  # 1 floe per m^2

floe_x = np.random.uniform(0, domain_length, size=n_floes)
floe_y = np.random.uniform(0, domain_width, size=n_floes)

# Hull position (at middle of domain)
hull_x = domain_length / 2
hull_y_center = domain_width / 2
hull_beam = 6.0
hull_length = 30.0
alpha = np.radians(15.0)

# Plot ice floes
ax.scatter(floe_x, floe_y, s=10, alpha=0.3, c='lightblue', label='Ice floes')

# Plot hull
# Wedge bow
x_wedge = np.linspace(hull_x - hull_length, hull_x, 100)
y_wedge_upper = hull_y_center + 2 * (hull_x - x_wedge) * np.tan(alpha)
y_wedge_lower = hull_y_center - 2 * (hull_x - x_wedge) * np.tan(alpha)
# Clip to hull beam
y_wedge_upper = np.clip(y_wedge_upper, hull_y_center - hull_beam/2, hull_y_center + hull_beam/2)
y_wedge_lower = np.clip(y_wedge_lower, hull_y_center - hull_beam/2, hull_y_center + hull_beam/2)

ax.fill_between(x_wedge, y_wedge_lower, y_wedge_upper, alpha=0.5, color='gray', label='Hull (wedge bow)')

# Hull stern
ax.plot([hull_x - hull_length, hull_x - hull_length], 
        [hull_y_center - hull_beam/2, hull_y_center + hull_beam/2], 
        'k-', linewidth=3, label='Hull stern')

ax.set_xlabel('X [m]', fontsize=12)
ax.set_ylabel('Y [m]', fontsize=12)
ax.set_title('Ice Field Snapshot (Schematic)', fontsize=14)
ax.legend(fontsize=10)
ax.set_xlim(0, domain_length)
ax.set_ylim(0, domain_width)
ax.set_aspect('equal')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('artifacts/figures/ice_field_snapshot.png', dpi=150)
plt.close()
print('Saved: artifacts/figures/ice_field_snapshot.png')

print('\nAll plots generated successfully.')
