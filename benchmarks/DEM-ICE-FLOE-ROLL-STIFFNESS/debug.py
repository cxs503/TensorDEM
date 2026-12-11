#!/usr/bin/env python3
"""Debug: Floating Ice Floe Roll Stiffness."""
import math
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from tensordem.floe_6dof import (
    analytic_metacentric_height,
    analytic_roll_stiffness,
    righting_moment,
    attitude_potential,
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

draught = (rho_ice / rho_water) * t
V_sub_flat = math.pi * R**2 * draught
GM_analytic = analytic_metacentric_height(R, t, rho_ice, rho_water)
k_phi_analytic = analytic_roll_stiffness(R, t, rho_ice, rho_water, g)

print(f"Analytic GM: {GM_analytic}")
print(f"Analytic k_phi: {k_phi_analytic}")
print(f"Flat V_sub: {V_sub_flat}")
print()

for deg in [1.0, 2.0, 3.0, 5.0, 10.0]:
    phi = math.radians(deg)
    res = attitude_potential(R, t, phi, water)
    M = res['moment']
    V = res['volume']
    GM_num = M / (rho_water * g * V * phi) if phi != 0 else 0
    print(f"phi={deg:4.1f} deg: M={M:8.3f} Nm, V={V:8.5f} m3, M/phi={M/phi:8.3f}, GM_eff={GM_num:.4f}")
