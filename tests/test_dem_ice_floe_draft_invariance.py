"""Regression test for the DEM-ICE-FLOE-DRAFT-INVARIANCE benchmark (m30564).

Fixes the ``buoyancy_potential`` energy-ledger defect found while running the
benchmark: the old implementation pinned ``U_b = 0`` for fully-submerged disks
(``h <= -R``), so ``dU_b/dh = 0`` there while the buoyancy force is non-zero.
For lattice floes whose deep particles sit below ``-R`` this broke the
undamped energy ledger (drift ~1e3 J vs the ~1e-3 J scale of the oscillation).

The fixed function uses the closed form ``U_b = -rho_w g t pi R^2 h`` for
``h <= -R`` so that ``dU_b/dh = -F_b`` holds on the whole domain.

Regression: the two tests below FAIL on the pre-fix code (``dU/dh`` mismatch
and ``drift/scale`` ~ 3.9e2) and PASS on the fixed code.
"""
from __future__ import annotations

import math
import unittest

import torch

torch.set_num_threads(1)

from tensordem.buoyancy_wet import WetCouplingConfig, compute_buoyancy_force
from tensordem.floe_buoyancy import (
    RigidHeaveFloe,
    analytic_heave_period,
    buoyancy_potential,
    discrete_buoyancy_profile,
    discrete_stiffness,
    hex_lattice_floe,
    mean_period,
    upward_crossing_periods,
)

RHO_ICE = 900.0
RHO_WATER = 1000.0
GRAVITY = 9.81
THICKNESS = 1.0
RADIUS = 0.1
N = 100


def _cfg(wet_drag: float = 0.0) -> WetCouplingConfig:
    return WetCouplingConfig(enabled=True, water_density=RHO_WATER, gravity=GRAVITY,
                             water_level=0.0, wet_drag_coeff=wet_drag)


class BuoyancyPotentialDerivativeTests(unittest.TestCase):
    """dU_b/dh must equal -F_b on the whole domain (including h <= -R)."""

    def test_derivative_matches_force_for_fully_submerged(self):
        # The pre-fix code returned U_b = 0 (constant) for h <= -R, so the
        # finite-difference derivative was 0 while -F_b = -rho_w g t pi R^2.
        for h in (-0.15, -0.12, -0.1):
            eps = 1e-6
            dU = (buoyancy_potential(RADIUS, h + eps, RHO_WATER, GRAVITY, THICKNESS)
                  - buoyancy_potential(RADIUS, h - eps, RHO_WATER, GRAVITY, THICKNESS)) \
                / (2.0 * eps)
            pos = torch.tensor([[0.0, h]], dtype=torch.float64)
            f_b = float(compute_buoyancy_force(
                pos, RADIUS, THICKNESS, RHO_ICE, _cfg())[:, 1].sum())
            self.assertLess(abs(dU + f_b) / abs(f_b), 1e-6,
                            msg=f"h={h}: dU/dh={dU} should be -F_b={-f_b}")

    def test_derivative_matches_force_across_boundary(self):
        # Continuity of the derivative at the h = -R boundary (closed form vs
        # Simpson leg must agree to quadrature accuracy).
        h = -RADIUS
        eps = 1e-6
        dU = (buoyancy_potential(RADIUS, h + eps, RHO_WATER, GRAVITY, THICKNESS)
              - buoyancy_potential(RADIUS, h - eps, RHO_WATER, GRAVITY, THICKNESS)) \
            / (2.0 * eps)
        pos = torch.tensor([[0.0, h]], dtype=torch.float64)
        f_b = float(compute_buoyancy_force(
            pos, RADIUS, THICKNESS, RHO_ICE, _cfg())[:, 1].sum())
        self.assertLess(abs(dU + f_b) / abs(f_b), 1e-4)


class LatticeEnergyLedgerTests(unittest.TestCase):
    """Undamped free decay of a lattice floe must conserve the total energy."""

    def _equilibrium(self, offsets: torch.Tensor) -> float:
        mass = RHO_ICE * math.pi * RADIUS ** 2 * THICKNESS * len(offsets)
        lo = -float(offsets.abs().max()) - RADIUS
        hi = float(offsets.abs().max()) + RADIUS
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if discrete_buoyancy_profile(offsets, RADIUS, THICKNESS, RHO_ICE,
                                         _cfg(), mid) > mass * GRAVITY:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def test_undamped_lattice_energy_drift_is_small(self):
        # Pre-fix: drift/scale ~ 3.9e2 (energy not conserved for deep particles).
        # Post-fix: drift/scale < 1e-3 (the integrator's own energy error).
        offsets = hex_lattice_floe(RADIUS, N)
        mass = RHO_ICE * math.pi * RADIUS ** 2 * THICKNESS * N
        y_eq = self._equilibrium(offsets)
        k = discrete_stiffness(offsets, RADIUS, THICKNESS, RHO_ICE, _cfg(), y_eq)
        period = analytic_heave_period(mass, k)
        amp = 0.02
        dt = period / 2000.0
        floe = RigidHeaveFloe(offsets, RADIUS, THICKNESS, RHO_ICE, _cfg(),
                              dt, y0=y_eq + amp)
        floe.run(int(4.0 * period / dt), record_every=max(int(0.02 * period / dt), 1),
                 record_energy=True)
        energy = floe.trajectory.energy
        scale = 0.5 * k * amp ** 2
        self.assertLess((max(energy) - min(energy)) / scale, 1e-3)


if __name__ == "__main__":
    unittest.main()
