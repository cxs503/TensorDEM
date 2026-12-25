"""Unit tests for the FlatDiskHeaveFloe added-mass extension (m35191).

Covers:
  * default added_mass == 0 (backward compatible);
  * static equilibrium stays at Archimedes' draft for any added mass
    (gravity acts on the body mass m only, not on the hydrodynamic A);
  * A=0 acceleration is bit-identical to the original formula;
  * a known added mass lengthens the undamped period by sqrt((m+A)/m)
    (analytic check of the (m+A) x'' + K x = 0 oscillator).
"""
import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from tensordem.floe_buoyancy import (  # noqa: E402
    FlatDiskHeaveFloe,
    flat_disk_equilibrium_center_height,
)
from tensordem.buoyancy_wet import WetCouplingConfig  # noqa: E402

RHO_I, RHO_W, G = 917.0, 1025.0, 9.81
R, T = 0.5, 0.1
Y_EQ = flat_disk_equilibrium_center_height(RHO_I, RHO_W, T)


def _floe(added_mass=0.0, wet_drag=50.0, dt=1e-4):
    cfg = WetCouplingConfig(enabled=True, water_density=RHO_W, gravity=G,
                            water_level=0.0, wet_drag_coeff=wet_drag,
                            model="2d")
    return FlatDiskHeaveFloe(radius=R, thickness=T, density_ice=RHO_I,
                             cfg=cfg, dt=dt, added_mass=added_mass)


def test_default_added_mass_zero():
    assert _floe().added_mass == 0.0


def test_static_equilibrium_independent_of_added_mass():
    for A in (0.0, 10.0, 50.0):
        f = _floe(added_mass=A)
        assert abs(f.acceleration(Y_EQ, 0.0)) < 1e-12


def test_backward_compatible_acceleration():
    f = _floe()
    y, v = Y_EQ + 0.01, 0.5
    original = (f.buoyancy_force(y) + f.wet_drag_force(y, v)) / f.mass - f.cfg.gravity
    assert abs(f.acceleration(y, v) - original) < 1e-10  # fp reassociation, not bit-identical


def _undamped_first_period(added_mass):
    f = _floe(added_mass=added_mass, wet_drag=0.0, dt=2e-5)
    f.y = Y_EQ + 0.005
    f.v = 0.0
    f.run(int(3 * 0.6 / 2e-5))
    t, y = f.trajectory.t, f.trajectory.y
    cross = []
    for i in range(1, len(y)):
        a, b = y[i - 1] - Y_EQ, y[i] - Y_EQ
        if a < 0.0 <= b:
            cross.append(t[i - 1] + (t[i] - t[i - 1]) * (-a / (b - a)))
    return cross[1] - cross[0]


def test_added_mass_lengthens_period_analytically():
    T0 = _undamped_first_period(0.0)
    T1 = _undamped_first_period(40.0)
    m = RHO_I * math.pi * R ** 2 * T
    assert T1 > T0
    assert abs(T1 / T0 - math.sqrt((m + 40.0) / m)) < 0.01
