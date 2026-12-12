#!/usr/bin/env python3
"""Diagnose the 2-D servo at 1e5 Pa with the DEFAULT dense packing (1220, gap=0.30)."""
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


def main() -> int:
    # default dense packing: 1220 particles, gap=0.30 (phi_gap~0.80)
    case = PlaneShear2DCase(
        I_target=0.1,
        n_particles=1220,
        radius=5.0e-3,
        width=0.40,
        gap=0.30,
        normal_stress=1.0e5,
        density=2500.0,
        kn=1.0e5,
        mu_p=0.4,
        seed=0,
    )
    cell = RoughWallShearCell(case)
    v_scale = case.velocity_scale
    print(f"v_scale={v_scale:.3f} max_servo_v={0.2*v_scale:.3f} dt={cell.dt:.3e}")
    print(f"initial gap_eff={cell.gap_eff:.4f} y_top={cell.y_top:.4f}")
    block = 10
    n_settle = int(case.settle_time_units * case.diameter / v_scale / cell.dt)
    print(f"settle steps={n_settle}")
    for i in range(0, n_settle, max(1, n_settle // 20)):
        cell.advance(block, servo=True)
        m = cell.measure()
        print(f"  step {i:5d} gap_eff={m['gap_eff']:.4f} p_wall={m['p_wall']:.1f} "
              f"phi_gap={m['phi_gap']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
