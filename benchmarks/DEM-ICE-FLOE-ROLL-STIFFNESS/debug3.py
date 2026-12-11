#!/usr/bin/env python3
"""Debug: Floating Ice Floe Roll Stiffness - small angles."""
import math
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from tensordem.floe_6dof import (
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

GM_analytic = 1.3788888888888886
V_sub = 0.5654866776461628
k_phi_analytic = 7649.281739851877

for deg in [0.1, 0.5, 1.0, 2.0, 3.0]:
    phi = math.radians(deg)
    res = attitude_potential(R, t, phi, water)
    M = res['moment']
    print(f"phi={deg:4.1f} deg: M={M:8.3f} Nm, M/phi={M/phi:8.3f}, GM_eff={M/(rho_water*g*V_sub*phi):.4f}")
