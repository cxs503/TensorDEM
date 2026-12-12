"""Regression tests for the flat-disk (vertical-cylinder) floe buoyancy model.

This is the R2 fix for the DEM-ICE-FLOE-ARCHIMEDES-SWEEP benchmark (m31647).

Root cause of the R1 FAIL: the benchmark drove the 2-D circular-disk kernels
(``equilibrium_center_height`` / ``linear_heave_stiffness`` /
``RigidHeaveFloe``), which model a *horizontal* cylinder (a circle of radius
R in the vertical plane, extruded by the thickness t).  In that geometry the
settled draft is O(R) and the waterplane is a rectangle ``t * chord(h)``, so
the draft came out ~1.3-1.8 m and the heave period ~2.2-3.2 s -- incompatible
with the flat-disk reference (draft O(t), waterplane a full circle of radius
R).  The fix adds the flat-disk anchors (``flat_disk_*``) and the
``FlatDiskHeaveFloe`` rigid heave integrator.

These tests fail before the fix (the ``flat_disk_*`` symbols and
``FlatDiskHeaveFloe`` do not exist) and pass after.
"""
from __future__ import annotations

import math
import unittest

import torch

torch.set_num_threads(1)

from tensordem.buoyancy_wet import WetCouplingConfig
from tensordem.floe_buoyancy import (
    FlatDiskHeaveFloe,
    equilibrium_center_height,
    flat_disk_draft,
    flat_disk_equilibrium_center_height,
    flat_disk_heave_period,
    flat_disk_heave_stiffness,
    mean_period,
    upward_crossing_periods,
)

RHO_WATER = 1000.0
G = 9.81
R = 1.0
T = 0.2


def _cfg(wet_drag_coeff: float = 0.0) -> WetCouplingConfig:
    return WetCouplingConfig(
        enabled=True,
        water_density=RHO_WATER,
        gravity=G,
        water_level=0.0,
        wet_drag_coeff=wet_drag_coeff,
        model="2d",
    )


class TestFlatDiskAnchors(unittest.TestCase):
    """Analytic flat-disk (vertical-cylinder) anchors."""

    def test_draft_is_linear_in_ratio(self):
        # d = (rho_i / rho_w) * t, exactly, at every ratio.
        for ratio in (0.7, 0.8, 0.9, 0.95):
            d = flat_disk_draft(ratio * RHO_WATER, RHO_WATER, T)
            self.assertAlmostEqual(d, ratio * T, places=12)

    def test_equilibrium_center_height(self):
        # y_eq = t * (1/2 - ratio); draft = t/2 - y_eq = ratio * t.
        for ratio in (0.7, 0.8, 0.9, 0.95):
            y_eq = flat_disk_equilibrium_center_height(ratio * RHO_WATER, RHO_WATER, T)
            self.assertAlmostEqual(y_eq, T * (0.5 - ratio), places=12)
            self.assertAlmostEqual(T / 2.0 - y_eq, ratio * T, places=12)

    def test_heave_stiffness_is_full_circle_waterplane(self):
        # K = rho_w * g * pi * R^2, independent of the draft.
        K = flat_disk_heave_stiffness(RHO_WATER, G, R)
        self.assertAlmostEqual(K, RHO_WATER * G * math.pi * R ** 2, places=9)

    def test_heave_period_matches_waterplane_stiffness(self):
        # T = 2*pi*sqrt(rho_i * t / (rho_w * g)) = 2*pi*sqrt(ratio * t / g).
        for ratio, T_ref in (
            (0.7, 0.750601),
            (0.8, 0.802427),
            (0.9, 0.851102),
            (0.95, 0.874424),
        ):
            T_act = flat_disk_heave_period(ratio * RHO_WATER, RHO_WATER, G, R, T)
            self.assertAlmostEqual(T_act, T_ref, delta=1e-4)
            self.assertAlmostEqual(
                T_act, 2.0 * math.pi * math.sqrt(ratio * T / G), places=9
            )


class TestFlatDiskHeaveDynamics(unittest.TestCase):
    """The FlatDiskHeaveFloe free-decay period matches the analytic anchor."""

    def _measure_period(self, ratio: float) -> float:
        rho_ice = ratio * RHO_WATER
        y_eq = flat_disk_equilibrium_center_height(rho_ice, RHO_WATER, T)
        draft = flat_disk_draft(rho_ice, RHO_WATER, T)
        # Offset within the linear (partially-submerged) regime.
        offset = 0.5 * min(draft, T - draft)
        floe = FlatDiskHeaveFloe(
            radius=R, thickness=T, density_ice=rho_ice, cfg=_cfg(),
            dt=0.0005, y0=y_eq + offset,
        )
        traj = floe.run(n_steps=40000, record_every=5)
        periods = upward_crossing_periods(traj.t, traj.y, y_eq)
        self.assertGreaterEqual(len(periods), 3)
        return mean_period(periods, skip=1)

    def test_free_decay_period_matches_analytic(self):
        for ratio in (0.7, 0.9, 0.95):
            T_dyn = self._measure_period(ratio)
            T_ref = flat_disk_heave_period(ratio * RHO_WATER, RHO_WATER, G, R, T)
            self.assertLess(abs(T_dyn - T_ref) / T_ref, 1e-3)

    def test_equilibrium_is_force_balanced(self):
        # At y_eq the buoyancy exactly balances the weight (net force ~ 0).
        for ratio in (0.7, 0.9, 0.95):
            rho_ice = ratio * RHO_WATER
            y_eq = flat_disk_equilibrium_center_height(rho_ice, RHO_WATER, T)
            floe = FlatDiskHeaveFloe(
                radius=R, thickness=T, density_ice=rho_ice, cfg=_cfg(),
                dt=0.001, y0=y_eq,
            )
            net = floe.buoyancy_force(y_eq) - floe.mass * G
            self.assertLess(abs(net), 1e-6 * floe.mass * G)


class TestGeometryMismatchRegression(unittest.TestCase):
    """The R1 bug: the 2-D circular-disk (horizontal-cylinder) model gives a
    draft O(R), not the flat-disk draft O(t).  This test pins the distinction
    so a future edit cannot silently conflate the two geometries."""

    def test_2d_circle_draft_is_not_the_flat_disk_draft(self):
        ratio = 0.9
        # 2-D circle (horizontal cylinder): draft = R - h_eq, O(R).
        h_eq = equilibrium_center_height(ratio * RHO_WATER, RHO_WATER, R)
        d_circle = R - h_eq
        # Flat disk (vertical cylinder): draft = ratio * t, O(t).
        d_disk = flat_disk_draft(ratio * RHO_WATER, RHO_WATER, T)
        self.assertAlmostEqual(d_disk, ratio * T, places=12)
        # The two geometries are materially different (the R1 FAIL).
        self.assertGreater(d_circle, 1.0)      # O(R)
        self.assertLess(d_disk, T)              # O(t)
        self.assertGreater(abs(d_circle - d_disk) / d_disk, 5.0)


if __name__ == "__main__":
    unittest.main()
