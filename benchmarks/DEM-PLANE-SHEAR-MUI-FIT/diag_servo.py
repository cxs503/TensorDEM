#!/usr/bin/env python3
"""Diagnostic: trace the servo's pressure/gap time series for one I point.

Runs the 2-D plane-shear cell at a single I_target and prints, at regular
intervals, the wall pressure, bulk pressure, effective gap, top-wall height,
and the measured inertial number.  This isolates whether the servo is
(a) too slow to build pressure during compaction, or
(b) unable to hold pressure during shear (dilation outruns the servo).

Usage::

    PYTHONPATH=src python benchmarks/DEM-PLANE-SHEAR-MUI-FIT/diag_servo.py \
        --I 0.05 --settle-units 20
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BENCH_DIR = Path(__file__).resolve().parent
SHEAR_DIR = BENCH_DIR.parent / "plane_shear_mu_i"
for _p in (str(REPO / "src"), str(SHEAR_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from plane_shear_2d import PlaneShear2DCase, RoughWallShearCell  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--I", type=float, default=0.05)
    ap.add_argument("--settle-units", type=float, default=20.0)
    ap.add_argument("--shear-settle-strain", type=float, default=0.2)
    ap.add_argument("--strain-measure", type=float, default=0.3)
    ap.add_argument("--every", type=int, default=200,
                    help="print every N samples")
    args = ap.parse_args(argv)

    case = PlaneShear2DCase(
        I_target=args.I, seed=20261112, n_particles=800,
        radius=0.005, width=0.40, gap=0.21,
        normal_stress=1000.0, density=2500.0,
        kn=1.0e5, kt_ratio=0.5, zeta=0.2,
        mu_p=0.4, mu_rolling=0.0,
        settle_time_units=args.settle_units,
        shear_settle_strain=args.shear_settle_strain,
        strain_measure=args.strain_measure, sample_every=20,
        init_mode="random", polydispersity=0.25,
        wall_translate=True,
    )
    cell = RoughWallShearCell(case)
    v_wall = cell.v_wall
    t_inertial = case.diameter / case.velocity_scale
    settle_steps = int(math.ceil(case.settle_time_units * t_inertial / cell.dt))
    block = 20
    print(f"I_target={args.I}  v_scale={case.velocity_scale:.4f} m/s  "
          f"dt={cell.dt:.3e} s  settle_steps={settle_steps}  "
          f"gap0={case.gap}  v_wall={v_wall:.5f} m/s")
    print(f"servo_gain={case.servo_gain}  max_servo_v={0.05*case.velocity_scale:.4f} m/s")
    print(f"{'phase':<10} {'step':>8} {'t(s)':>10} {'p_wall':>10} {'p_bulk':>10} "
          f"{'gap_eff':>10} {'y_top':>10} {'I_bulk':>8} {'mu_bulk':>8}")

    # --- compaction ---
    cell.v_wall = 0.0
    cell._set_wall_kinematics(0.0)
    done = 0
    n = 0
    while done < settle_steps:
        ns = min(block, settle_steps - done)
        cell.advance(ns)
        done += ns
        n += 1
        if n % args.every == 0:
            m = cell.measure()
            print(f"{'settle':<10} {done:>8} {cell.time:>10.4f} "
                  f"{m['p_wall']:>10.1f} {m['p_bulk']:>10.1f} "
                  f"{m['gap_eff']:>10.4f} {m['y_top']:>10.4f} "
                  f"{m['I_bulk']:>8.4f} {m['mu_bulk']:>8.4f}")
    m = cell.measure()
    print(f"{'settleEND':<10} {done:>8} {cell.time:>10.4f} "
          f"{m['p_wall']:>10.1f} {m['p_bulk']:>10.1f} "
          f"{m['gap_eff']:>10.4f} {m['y_top']:>10.4f} "
          f"{m['I_bulk']:>8.4f} {m['mu_bulk']:>8.4f}")

    # --- shear ---
    cell.v_wall = v_wall
    cell._set_wall_kinematics(0.0)
    t0 = cell.time
    gamma = 0.0
    n = 0
    while gamma < case.shear_settle_strain + case.strain_measure:
        cell.advance(block)
        m = cell.measure()
        gamma = (cell.time - t0) * cell.shear_rate
        n += 1
        if n % args.every == 0:
            print(f"{'shear':<10} {n*block:>8} {cell.time:>10.4f} "
                  f"{m['p_wall']:>10.1f} {m['p_bulk']:>10.1f} "
                  f"{m['gap_eff']:>10.4f} {m['y_top']:>10.4f} "
                  f"{m['I_bulk']:>8.4f} {m['mu_bulk']:>8.4f}")
    m = cell.measure()
    print(f"{'shearEND':<10} {n*block:>8} {cell.time:>10.4f} "
          f"{m['p_wall']:>10.1f} {m['p_bulk']:>10.1f} "
          f"{m['gap_eff']:>10.4f} {m['y_top']:>10.4f} "
          f"{m['I_bulk']:>8.4f} {m['mu_bulk']:>8.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
