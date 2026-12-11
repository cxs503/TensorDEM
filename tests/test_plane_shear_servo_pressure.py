"""Regression test: the 2-D plane-shear servo must be able to build pressure.

Root cause of the m31369 FAIL: the constant-stress servo was a P-controller
with ``servo_gain = 0.05`` and a velocity clip of ``0.05 * v_scale``.  The
maximum wall speed was therefore ``0.05 * v_scale``, and with the 20-unit
compaction budget the top wall could only travel ~0.01 m — far short of the
compression needed to raise the confining stress to the 1000 Pa target.  The
measured ``p_bulk`` sat at 125-720 Pa, which inflated ``I_bulk`` (since
``I = gammadot d / sqrt(P/rho)`` uses the *measured* P) and distorted the
mu(I) fit.

The fix raises the servo authority (``servo_gain`` 0.05 -> 0.2, clip
0.05 -> 0.2 of ``v_scale``) and the compaction budget (20 -> 60 units).  This
test asserts the *physical* precondition that the whole benchmark depends on:
after a compaction phase, the servo must have driven the wall pressure to a
substantial fraction of the target.  With the old gain the pressure stays in
the tens of Pa; with the fixed gain it reaches the hundreds-to-1000 Pa range.

The test uses a reduced cell (200 disks) and a short compaction (12 units) so
it runs in well under a minute.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
for _p in (str(REPO / "src"), str(REPO / "benchmarks" / "plane_shear_mu_i")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from plane_shear_2d import PlaneShear2DCase, RoughWallShearCell  # noqa: E402


def _compact(case: PlaneShear2DCase) -> dict:
    """Run the compaction phase only and return the final measurement."""
    cell = RoughWallShearCell(case)
    cell.v_wall = 0.0
    cell._set_wall_kinematics(0.0)
    t_inertial = case.diameter / case.velocity_scale
    settle_steps = int(math.ceil(case.settle_time_units * t_inertial / cell.dt))
    block = 200
    done = 0
    m = None
    while done < settle_steps:
        n = min(block, settle_steps - done)
        cell.advance(n)
        done += n
        m = cell.measure()
    return m


def test_servo_builds_pressure() -> None:
    """After compaction the wall pressure must be a substantial fraction of P.

    Pre-fix (servo_gain=0.05): p_wall stays in the tens of Pa -> FAIL.
    Post-fix (servo_gain=0.2): p_wall reaches the hundreds of Pa -> PASS.
    """
    case = PlaneShear2DCase(
        I_target=0.05, seed=20261112, n_particles=200,
        radius=0.005, width=0.20, gap=0.10,
        normal_stress=1000.0, density=2500.0,
        kn=1.0e5, kt_ratio=0.5, zeta=0.2,
        mu_p=0.4, mu_rolling=0.0,
        settle_time_units=12.0,
        shear_settle_strain=0.2, strain_measure=0.3,
        sample_every=20, init_mode="random", polydispersity=0.25,
        wall_translate=True,
    )
    m = _compact(case)
    # The servo must drive the wall pressure to at least 30 % of the target.
    # (Pre-fix the pressure is < 100 Pa, i.e. < 10 % of target.)
    assert m["p_wall"] > 0.30 * case.normal_stress, (
        f"servo failed to build pressure: p_wall={m['p_wall']:.1f} Pa "
        f"(< 30 % of target {case.normal_stress} Pa); "
        f"gap_eff={m['gap_eff']:.4f} m"
    )


def test_servo_gain_authority() -> None:
    """The servo gain must be high enough to move the wall at a useful speed.

    The maximum servo speed is ``servo_gain * v_scale`` (the clip must not be
    the binding constraint).  Pre-fix the gain was 0.05, giving a max speed of
    0.05 * v_scale; the fix raises it to 0.2 * v_scale.
    """
    case = PlaneShear2DCase(
        I_target=0.05, normal_stress=1000.0, density=2500.0,
    )
    v_scale = case.velocity_scale
    # The gain alone (before clipping) must allow at least 0.1 * v_scale.
    assert case.servo_gain >= 0.1, (
        f"servo_gain={case.servo_gain} is too low: max servo speed "
        f"{case.servo_gain * v_scale:.4f} m/s is insufficient to build "
        f"pressure within the compaction budget"
    )
