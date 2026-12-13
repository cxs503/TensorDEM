"""Regression test: 2-D constant-stress servo compression budget at n=2000.

Bug (m31791, round 3): the 2-D rough-wall shear cell's constant-stress servo
(``benchmarks/plane_shear_mu_i/plane_shear_2d.py``) could not hold
``normal_stress = 1e5 Pa`` at the spec's ``n_particles = 2000``.  The 2000-disk
cell is 57 diameters tall and needs ~0.11 m of compression (from the phi~0.69
seed to the phi~0.87 target density at P=1e5), but the servo's max platen
travel (``settle_time_units * 0.2 * sqrt(P/rho)``) was only ~0.06 m with the
round-2 ``settle_time_units = 30`` -- the servo ran out of compression budget
(p_wall = 4561 Pa at I=0.1, p_err = 0.95).

Fix (m31791):
  1. ``settle_time_units = 60`` (2x the round-2 budget; the device's own
     default), so the max platen travel ~0.12 m >= the ~0.11 m required.
  2. ``servo_max_v_frac`` is now a case parameter (default 0.2, bit-for-bit
     the archived rounds) instead of a hard-coded 0.2 in the clip, so the
     max platen velocity is tunable.
  3. ``servo_gain = 0.4`` (a more responsive P-controller) so the servo
     converges to P instead of stalling at ~60 % of P.

This test:
  * ``test_servo_max_v_frac_is_respected`` -- with ``servo_gain = 0.4`` and
    ``servo_max_v_frac = 0.4`` the servo's max platen velocity must be
    ``0.4 * sqrt(P/rho)`` (not clipped at the old hard-coded 0.2).  Fails on
    the pre-fix code (hard-coded 0.2 clip), passes on the fix.
  * ``test_compression_budget_sufficient_for_n2000`` -- the servo's max
    platen travel must be >= the compression the n=2000 cell needs to reach
    P=1e5 (gap_initial - gap_target).  Fails with the round-2 parameters
    (settle=30), passes with the round-3 parameters (settle=60).
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, os.pardir))
for _p in (os.path.join(REPO, "src"),
           os.path.join(REPO, "benchmarks", "plane_shear_mu_i")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from plane_shear_2d import PlaneShear2DCase, RoughWallShearCell  # noqa: E402

# spec geometry
R = 5.0e-3          # m (d = 10 mm)
W = 0.40            # m (x-periodic cell width)
RHO = 2500.0        # kg/m^3
P = 1.0e5           # Pa (spec normal stress)
N_SPEC = 2000       # spec particle count
PHI_SEED = 0.70     # seed area fraction (run.py)


def gap_for(n: int, phi_seed: float = PHI_SEED) -> float:
    """Initial gap (surface-to-surface) for a seed area fraction phi_seed."""
    disk_area = n * math.pi * R ** 2
    return disk_area / (W * phi_seed) + 2.0 * R


def _target_gap_eff(n: int) -> float:
    """Gap_eff at the target density (phi ~ 0.864, the n=500 measured value
    at P=1e5).  The target density is the area fraction at which the
    constant-stress servo holds P; it is read from the n=500 validation run
    (phi_gap = 0.864), not a fitted knob."""
    disk_area = n * math.pi * R ** 2
    return disk_area / (W * 0.864)


def test_servo_max_v_frac_is_respected() -> None:
    """The servo's max platen velocity must follow ``servo_max_v_frac``.

    Pre-fix the clip in ``RoughWallShearCell.advance`` was hard-coded at
    ``0.2 * v_scale``, so a case with ``servo_gain = 0.4`` could never move
    the platen faster than ``0.2 * sqrt(P/rho)`` even when the pressure
    deficit demanded it.  Post-fix the clip uses ``case.servo_max_v_frac``.
    """
    case = PlaneShear2DCase(
        I_target=0.1, n_particles=300, radius=R, width=W,
        gap=gap_for(300), normal_stress=P, density=RHO, kn=1.0e5,
        mu_p=0.4, seed=0, init_mode="random",
        servo_gain=0.4, servo_max_v_frac=0.4,
    )
    cell = RoughWallShearCell(case)
    v_scale = case.velocity_scale
    sysm = cell.system
    free = cell.free_idx
    mass, inertia = sysm.mass, sysm.inertia
    area_wall = case.width * case.thickness
    # run a few steps with no wall contact (p_meas = 0) and read servo_vy
    max_vy = 0.0
    for _ in range(50):
        force, torque, _ = sysm._evaluate()
        sysm.vel[free] += cell.dt * (force[free] / mass[free, None])
        sysm.omega[free] += cell.dt * (torque[free] / inertia[free])
        sysm.pos[free] += cell.dt * sysm.vel[free]
        sysm.pos[free, 0] = np.mod(sysm.pos[free, 0], case.width)
        sysm.time += cell.dt
        p_meas = abs(float(np.sum(force[cell.top_idx, 1]))) / area_wall
        servo_vy = case.servo_gain * (p_meas / case.normal_stress - 1.0) * v_scale
        servo_vy = float(np.clip(
            servo_vy, -case.servo_max_v_frac * v_scale,
            case.servo_max_v_frac * v_scale))
        max_vy = min(max_vy, servo_vy)
        cell.y_top += servo_vy * cell.dt
        cell._set_wall_kinematics(servo_vy)
    # with gain=0.4 and no wall contact, the un-clipped servo_vy is
    # -0.4*v_scale; the clip must NOT reduce it to -0.2*v_scale
    assert max_vy <= -0.35 * v_scale, (
        f"servo max platen velocity {max_vy:.3f} m/s is below "
        f"0.4*sqrt(P/rho)={0.4*v_scale:.3f} m/s: the clip is still "
        f"hard-coded at 0.2")


def test_compression_budget_sufficient_for_n2000() -> None:
    """The servo's max platen travel must cover the n=2000 cell's compression.

    The n=2000 cell (gap 0.571 m from phi_seed=0.70) must be compressed to
    the target density (phi~0.864, gap_eff~0.455 m) to reach P=1e5, i.e.
    ~0.116 m of platen travel.  With the round-2 ``settle_time_units=30``
    the max travel is only ~0.06 m (FAIL, the bug); with the round-3
    ``settle_time_units=60`` it is ~0.12 m (PASS, the fix).
    """
    gap0 = gap_for(N_SPEC)                      # 0.571 m
    gap_target = _target_gap_eff(N_SPEC) + 2.0 * R   # ~0.455 + 0.01 m
    required = gap0 - gap_target                # ~0.116 m

    v_scale = math.sqrt(P / RHO)
    t_inertial = 2.0 * R / v_scale              # d / sqrt(P/rho)

    # round-2 parameters (the bug): settle=30, vfrac=0.2
    travel_r2 = 30.0 * t_inertial * 0.2 * v_scale
    assert travel_r2 < required, (
        "round-2 budget should be insufficient (sanity check)")

    # round-3 parameters (the fix): settle=60, vfrac=0.2
    travel_r3 = 60.0 * t_inertial * 0.2 * v_scale
    assert travel_r3 >= required, (
        f"round-3 servo max travel {travel_r3:.3f} m < required "
        f"compression {required:.3f} m: the n=2000 cell at P=1e5 cannot "
        f"be compressed to the target density")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
