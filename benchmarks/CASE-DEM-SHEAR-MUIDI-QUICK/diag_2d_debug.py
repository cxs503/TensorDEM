#!/usr/bin/env python3
"""Debug: track servo_vy and y_top over the settle phase at 1e5 Pa."""
from __future__ import annotations

import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))
for _p in (os.path.join(REPO, "src"), os.path.join(REPO, "benchmarks", "plane_shear_mu_i")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from plane_shear_2d import PlaneShear2DCase, RoughWallShearCell  # noqa: E402
import numpy as np


def main() -> int:
    case = PlaneShear2DCase(
        I_target=0.1, n_particles=1220, radius=5.0e-3, width=0.40, gap=0.30,
        normal_stress=1.0e5, density=2500.0, kn=1.0e5, mu_p=0.4, seed=0,
    )
    cell = RoughWallShearCell(case)
    v_scale = case.velocity_scale
    area_wall = case.width * case.thickness
    print(f"v_scale={v_scale:.3f} dt={cell.dt:.3e} y_top0={cell.y_top:.4f}")
    # manual step loop to inspect servo_vy
    sysm = cell.system
    free = cell.free_idx
    mass, inertia = sysm.mass, sysm.inertia
    for step in range(200):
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
        if step % 20 == 0:
            m = cell.measure()
            print(f"  step {step:4d} p_meas={p_meas:.1f} servo_vy={servo_vy:.4f} "
                  f"y_top={cell.y_top:.4f} gap_eff={m['gap_eff']:.4f} "
                  f"p_wall={m['p_wall']:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
