#!/usr/bin/env python3
"""Plot M vs phi for DEM-ICE-FLOE-ROLL-STIFFNESS."""
import math
import sys
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from tensordem.floe_6dof import (
    attitude_potential,
    analytic_roll_stiffness,
)
from tensordem.ice_channel import WaterEnvironment

R = 1.0
t = 0.2
rho_ice = 900.0
rho_water = 1000.0
g = 9.81

water = WaterEnvironment(
    water_density=rho_water,
    ice_density=rho_ice,
    gravity=g,
)

k_phi_analytic = analytic_roll_stiffness(R, t, rho_ice, rho_water, g)

phis_deg = np.linspace(0, 10, 100)
phis_rad = np.radians(phis_deg)
Ms = []
for phi in phis_rad:
    res = attitude_potential(R, t, phi, water)
    Ms.append(res['moment'])

Ms = np.array(Ms)

plt.figure(figsize=(8, 6))
plt.plot(phis_deg, Ms, 'b-', label='Numerical M(phi)')
plt.plot(phis_deg, k_phi_analytic * phis_rad, 'r--', label=f'Analytic M = k_phi * phi (k_phi={k_phi_analytic:.1f})')
plt.xlabel('Tilt Angle [deg]')
plt.ylabel('Righting Moment [Nm]')
plt.title('Floating Ice Floe: Righting Moment vs Tilt Angle')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('benchmarks/DEM-ICE-FLOE-ROLL-STIFFNESS/M_vs_phi.png')
print("Saved M_vs_phi.png")
