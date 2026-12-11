"""Regression test: Floating Ice Floe Roll Stiffness (DEM-ICE-FLOE-ROLL-STIFFNESS).

Verifies that the small-angle roll restoring stiffness k_phi matches the
closed-form analytic value within 1% tolerance.
"""
import math
import sys
import os

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tensordem.floe_6dof import (
    analytic_metacentric_height,
    analytic_roll_stiffness,
    righting_moment,
)
from tensordem.ice_channel import WaterEnvironment


@pytest.fixture
def water():
    return WaterEnvironment(
        water_density=1000.0,
        ice_density=900.0,
        gravity=9.81,
    )


@pytest.fixture
def floe_params():
    return {
        "R": 1.0,
        "t": 0.2,
        "rho_ice": 900.0,
        "rho_water": 1000.0,
        "g": 9.81,
    }


def test_roll_stiffness_small_angle(water, floe_params):
    """k_phi measured at 0.1-0.3 deg must match analytic within 1%."""
    R = floe_params["R"]
    t = floe_params["t"]
    rho_ice = floe_params["rho_ice"]
    rho_water = floe_params["rho_water"]
    g = floe_params["g"]

    GM_analytic = analytic_metacentric_height(R, t, rho_ice, rho_water)
    k_phi_analytic = analytic_roll_stiffness(R, t, rho_ice, rho_water, g)
    V_sub = math.pi * R**2 * (rho_ice / rho_water) * t

    tilts_rad = [math.radians(td) for td in [0.1, 0.2, 0.3]]
    moments = [righting_moment(R, t, phi, water) for phi in tilts_rad]

    phi_arr = np.array(tilts_rad)
    M_arr = np.array(moments)
    k_phi_numerical = float(np.sum(phi_arr * M_arr) / np.sum(phi_arr**2))

    rel_err = abs(k_phi_numerical - k_phi_analytic) / abs(k_phi_analytic)
    assert rel_err < 0.01, f"k_phi relative error {rel_err:.4%} exceeds 1% tolerance"
    assert k_phi_numerical > 0, "Measured k_phi must be positive"


def test_metacentric_height_positive(water, floe_params):
    """GM derived from numerical k_phi must be positive and match analytic."""
    R = floe_params["R"]
    t = floe_params["t"]
    rho_ice = floe_params["rho_ice"]
    rho_water = floe_params["rho_water"]
    g = floe_params["g"]

    GM_analytic = analytic_metacentric_height(R, t, rho_ice, rho_water)
    k_phi_analytic = analytic_roll_stiffness(R, t, rho_ice, rho_water, g)
    V_sub = math.pi * R**2 * (rho_ice / rho_water) * t

    tilts_rad = [math.radians(td) for td in [0.1, 0.2, 0.3]]
    moments = [righting_moment(R, t, phi, water) for phi in tilts_rad]

    phi_arr = np.array(tilts_rad)
    M_arr = np.array(moments)
    k_phi_numerical = float(np.sum(phi_arr * M_arr) / np.sum(phi_arr**2))
    GM_numerical = k_phi_numerical / (rho_water * g * V_sub)

    assert GM_numerical > 0, "GM must be positive (roll-stable)"
    rel_err = abs(GM_numerical - GM_analytic) / abs(GM_analytic)
    assert rel_err < 0.01, f"GM relative error {rel_err:.4%} exceeds 1% tolerance"
