#!/usr/bin/env python3
"""Debug: Floating Ice Floe Roll Stiffness - centroid."""
import math
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from tensordem.floe_6dof import (
    attitude_potential_batch,
    submerged_hydrostatics,
    _heave_equilibrium_batch,
    quat_from_euler,
    disk_quadrature,
)
from tensordem.ice_channel import WaterEnvironment
import torch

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

quad = disk_quadrature(24, 32)

for deg in [1.0, 2.0, 3.0, 5.0, 10.0]:
    phi = math.radians(deg)
    q = quat_from_euler(torch.tensor([phi]), torch.tensor([0.0]), torch.tensor([0.0]))
    z = _heave_equilibrium_batch(torch.tensor([R]), torch.tensor([t]), q, water, quad)
    state = submerged_hydrostatics(torch.tensor([R]), torch.tensor([t]), q, z, water, quad)
    cb = state.centroid_body[0]
    print(f"phi={deg:4.1f} deg: cb_body=({cb[0]:.4f}, {cb[1]:.4f}, {cb[2]:.4f}), V={state.volume[0]:.5f}")
