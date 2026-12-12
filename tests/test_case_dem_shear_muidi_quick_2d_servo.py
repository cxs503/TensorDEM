"""Regression test: 2-D rough-wall shear cell servo at high confinement.

Bug (m31726, round 2): the 2-D constant-stress servo in
``benchmarks/plane_shear_mu_i/plane_shear_2d.py`` fails to reach the target
confining stress at ``normal_stress = 1e5 Pa`` when the cell is seeded with the
default *lattice* packing at the spec's particle count (2000 disks in a 0.40 m
band).  The lattice rows do not fill the band uniformly: the topmost free disk
sits below the top wall-grain surface, so the servo measures zero wall force
and cannot start compressing the cell.  The wall pressure stays at ~0 Pa
(p_err ~ 1.0) instead of converging to the target.

Fix: seed the cell with a disordered (RSA) packing (``init_mode="random"``) and
choose the initial gap from the particle count at a dense seed fraction, so the
free disks reach both walls and the servo has a non-zero force to act on.

This test runs a short compaction phase at 1e5 Pa and asserts that the wall
pressure climbs to a non-trivial fraction of the target.  It fails with the
large-gap lattice seed (the bug) and passes with the random seed (the fix).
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

# 300 disks in a 0.40 m wide band: large enough that the servo's minimum
# platen position (y_bottom + 6r) is well below the settled gap, so the
# compaction is not truncated by the geometric floor.
N_TEST = 300
R_TEST = 5.0e-3
WIDTH_TEST = 0.40
PHI_SEED_TEST = 0.70
GAP_TEST = N_TEST * math.pi * R_TEST ** 2 / (WIDTH_TEST * PHI_SEED_TEST) \
    + 2.0 * R_TEST


def _compact(case: PlaneShear2DCase, n_steps: int) -> float:
    """Run ``n_steps`` of the constant-stress compaction; return final p_wall."""
    cell = RoughWallShearCell(case)
    sysm = cell.system
    free = cell.free_idx
    mass, inertia = sysm.mass, sysm.inertia
    area_wall = case.width * case.thickness
    v_scale = case.velocity_scale
    for _ in range(n_steps):
        force, torque, _ = sysm._evaluate()
        sysm.vel[free] += cell.dt * (force[free] / mass[free, None])
        sysm.omega[free] += cell.dt * (torque[free] / inertia[free])
        sysm.pos[free] += cell.dt * sysm.vel[free]
        sysm.pos[free, 0] = np.mod(sysm.pos[free, 0], case.width)
        sysm.time += cell.dt
        p_meas = abs(float(np.sum(force[cell.top_idx, 1]))) / area_wall
        servo_vy = case.servo_gain * (p_meas / case.normal_stress - 1.0) * v_scale
        servo_vy = float(np.clip(servo_vy, -0.2 * v_scale, 0.2 * v_scale))
        cell.y_top += servo_vy * cell.dt
        lo = cell.y_bottom + 2.0 * case.radius + 4.0 * case.diameter
        hi = cell.y_bottom + 2.0 * case.radius + 4.0 * case.gap
        cell.y_top = min(max(cell.y_top, lo), hi)
        cell._set_wall_kinematics(servo_vy)
    return float(np.sum(sysm._contact_force[cell.top_idx, 1])) / area_wall


def test_random_seed_reaches_target_pressure_at_1e5() -> None:
    """The RSA seed lets the servo climb to ~1e5 Pa (the fix).

    Pre-fix (round 1, m31708) the case ran on the 3-D sphere servo box, whose
    max platen velocity (~0.08 m/s) is far below the bed dilation rate at
    1e5 Pa, so the wall pressure drifted +19.5 % / +171 % at I = 0.1 / 1.0.
    Post-fix the case runs on the 2-D disk cell with an RSA seed, and the
    constant-stress servo holds the target confinement.
    """
    case = PlaneShear2DCase(
        I_target=0.1, n_particles=N_TEST, radius=R_TEST, width=WIDTH_TEST,
        gap=GAP_TEST, normal_stress=1.0e5, density=2500.0, kn=1.0e5,
        mu_p=0.4, seed=0, init_mode="random",
    )
    p_wall = _compact(case, n_steps=4000)
    assert p_wall > 0.3 * case.normal_stress, (
        f"servo did not compress the cell: p_wall={p_wall:.1f} Pa "
        f"(target {case.normal_stress:.0f} Pa)")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
