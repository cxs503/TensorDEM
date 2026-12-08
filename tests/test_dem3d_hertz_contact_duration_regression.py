"""Regression test for the DEM-HERTZ-CONTACT-DURATION benchmark (m30922).

Anchors the *dynamic* Hertz contact-duration time scale against the Johnson
(1985) closed form ``T_c = 2.87 (m^2 / (E*^2 R v))^(1/5)`` for the exact
benchmark scenario (steel sphere R = 0.01 m, rho = 7800, E = 2e11 Pa,
nu = 0.3, v = 1 m/s against a rigid wall).

This is a regression guard: if the shared Hertz primitives in
``tensordem.dem3d`` (``hertz_reduced_modulus`` / ``hertz_effective_radius`` /
``hertz_normal_force``) are ever altered so that E* or R* no longer follow the
sphere-rigid-wall convention, or the force law loses its ``delta^(3/2)``
shape, the measured contact duration and peak overlap will drift away from the
closed form and this test fails.

The benchmark tolerance is 5 %; this regression holds itself to 1 % on the
duration and 1 % on the peak overlap (both are physical acceptance criteria,
well inside the platform 15 % standard).
"""
from __future__ import annotations

import math
import unittest

import torch

from tensordem.dem3d import (
    hertz_effective_radius,
    hertz_normal_force,
    hertz_reduced_modulus,
)

# --- Benchmark scenario (case.json of DEM-HERTZ-CONTACT-DURATION) ---
RADIUS = 0.01
DENSITY = 7800.0
YOUNG = 2.0e11
POISSON = 0.3
V_IMPACT = 1.0
DT = 1.0e-6

# --- Independent closed-form reference (Johnson 1985, Eq. 13.2.4) ---
MASS = (4.0 / 3.0) * math.pi * RADIUS ** 3 * DENSITY
E_STAR = YOUNG / (1.0 - POISSON ** 2)
R_EFF = RADIUS
T_C_REF = 2.87 * (MASS ** 2 / (E_STAR ** 2 * R_EFF * V_IMPACT)) ** 0.2
# Peak overlap from energy balance: 1/2 m v^2 = (2/5) k delta_max^(5/2),
# with k = (4/3) E* sqrt(R*).
_K_HERTZ = (4.0 / 3.0) * E_STAR * math.sqrt(R_EFF)
DELTA_MAX_REF = (0.5 * MASS * V_IMPACT ** 2 / (0.4 * _K_HERTZ)) ** 0.4


def simulate_undamped_hertz_collision(max_steps: int = 100_000) -> dict:
    """Velocity-Verlet integration of the undamped Hertz normal law.

    Mirrors ``benchmarks/DEM-HERTZ-CONTACT-DURATION/run.py``: a single sphere
    (mass ``MASS``) approaches a rigid wall at ``V_IMPACT``; the contact
    duration is the time from first overlap (delta = 0) until delta returns to
    zero (linear interpolation for the exact zero-crossing).
    """
    delta = torch.tensor(0.0, dtype=torch.float64)
    vel = torch.tensor(V_IMPACT, dtype=torch.float64)
    t = 0.0
    max_overlap = 0.0

    for _ in range(max_steps):
        F = hertz_normal_force(delta, E_STAR, R_EFF)
        acc = -F / MASS
        vel_half = vel + 0.5 * acc * DT
        delta_new = delta + vel_half * DT

        if delta_new <= 0.0:
            if delta > 0.0:
                t += -delta * DT / (delta_new - delta)
            else:
                t += DT
            break

        F_new = hertz_normal_force(delta_new, E_STAR, R_EFF)
        acc_new = -F_new / MASS
        vel = vel_half + 0.5 * acc_new * DT
        delta = delta_new
        max_overlap = max(max_overlap, float(delta))
        t += DT
    else:
        raise RuntimeError("contact did not terminate within max_steps")

    return {"contact_duration_s": t, "max_overlap_m": max_overlap}


class HertzContactDurationRegression(unittest.TestCase):
    def test_closed_form_matches_independent_reference(self) -> None:
        # Guard against transcription drift in the reference value itself.
        self.assertAlmostEqual(T_C_REF, 5.3304e-05, delta=1e-8)

    def test_hertz_primitives_use_sphere_rigid_wall_convention(self) -> None:
        # E* = E/(1-nu^2) for a sphere against a rigid wall (not E/(2(1-nu^2))).
        self.assertAlmostEqual(
            hertz_reduced_modulus(YOUNG, POISSON, rigid_counterpart=True),
            E_STAR, places=6)
        # R* = R against a plane (not R/2).
        self.assertEqual(hertz_effective_radius(RADIUS, rigid_counterpart=True), R_EFF)

    def test_contact_duration_matches_closed_form_within_one_percent(self) -> None:
        got = simulate_undamped_hertz_collision()
        rel_err = abs(got["contact_duration_s"] - T_C_REF) / T_C_REF
        self.assertLess(rel_err, 0.01,
                        f"contact duration {got['contact_duration_s']:.6e} s "
                        f"vs closed form {T_C_REF:.6e} s (rel_err {rel_err:.4f})")

    def test_peak_overlap_matches_energy_balance_within_one_percent(self) -> None:
        got = simulate_undamped_hertz_collision()
        rel_err = abs(got["max_overlap_m"] - DELTA_MAX_REF) / DELTA_MAX_REF
        self.assertTrue(got["max_overlap_m"] > 0.0)
        self.assertLess(rel_err, 0.01,
                        f"peak overlap {got['max_overlap_m']:.6e} m "
                        f"vs energy balance {DELTA_MAX_REF:.6e} m "
                        f"(rel_err {rel_err:.4f})")


if __name__ == "__main__":
    unittest.main()
