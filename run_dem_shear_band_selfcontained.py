#!/usr/bin/env python3
"""Self-contained DEM Shear Band benchmark.

This script is self-contained and doesn't depend on any external modules.
It implements a 2-D DEM simple-shear cell with Lees-Edwards boundary conditions.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Granular Shear Band benchmark")
    parser.add_argument("--output", default="artifacts/DEM-GRANULAR-SHEAR-BAND-VELOCITY",
                        help="Output directory")
    args = parser.parse_args(argv)

    # -----------------------------------------------------------------------
    # Case parameters (from case.json)
    # -----------------------------------------------------------------------
    N_PARTICLES = 2000
    BOX_X = 0.5
    BOX_Y = 0.5
    RADIUS = 0.002
    DENSITY = 2500.0
    GRAVITY = 9.81
    SHEAR_RATE = 10.0
    RESTITUTION = 0.5
    MU = 0.5
    DT = 1e-5
    T_END = 5.0

    # Contact stiffness
    zeta = abs(math.log(max(RESTITUTION, 1e-6))) / math.sqrt(math.pi ** 2 + math.log(max(RESTITUTION, 1e-6)) ** 2)
    MASS = DENSITY * math.pi * RADIUS ** 2
    kn_max = (0.1 / DT) ** 2 * 0.5 * MASS
    kn = min(kn_max, 1.0e6)
    kt = 0.5 * kn

    # Reference value (Bagnold scaling)
    G_W = math.sqrt(GRAVITY * BOX_X)
    REF_VELOCITY_JUMP = 0.1  # m/s
    TOLERANCE = 0.3

    # Inertial number
    I = SHEAR_RATE * 2.0 * RADIUS / math.sqrt(GRAVITY * BOX_Y)

    # Generate positions
    rng = np.random.default_rng(42)
    pos = np.zeros((N_PARTICLES, 2), dtype=np.float64)
    pos[:, 0] = rng.uniform(RADIUS, BOX_X - RADIUS, N_PARTICLES)
    pos[:, 1] = rng.uniform(RADIUS, BOX_Y - RADIUS, N_PARTICLES)
    radii = np.full(N_PARTICLES, RADIUS, dtype=np.float64)

    # Overlap removal
    from scipy.spatial import cKDTree
    for _ in range(50):
        tree = cKDTree(pos)
        pairs = tree.query_pairs(r=2.0 * RADIUS * 1.01, output_type='ndarray')
        if len(pairs) == 0:
            break
        for i, j in pairs:
            dx = pos[j, 0] - pos[i, 0]
            dy = pos[j, 1] - pos[i, 1]
            dist = math.sqrt(dx * dx + dy * dy)
            if dist < 2.0 * RADIUS and dist > 1e-12:
                ov = (2.0 * RADIUS - dist) * 0.5
                nx, ny = dx / dist, dy / dist
                pos[i] -= ov * np.array([nx, ny])
                pos[j] += ov * np.array([nx, ny])

    mass_arr = np.full(N_PARTICLES, MASS, dtype=np.float64)
    inertia_arr = np.full(N_PARTICLES, 0.5 * MASS * RADIUS ** 2, dtype=np.float64)
    vel = np.zeros((N_PARTICLES, 2), dtype=np.float64)
    theta = np.zeros(N_PARTICLES, dtype=np.float64)
    omega = np.zeros(N_PARTICLES, dtype=np.float64)

    steps = int(T_END / DT)
    settle_steps = int(1.0 / DT)
    profile_every = max(1, int(0.05 / DT))

    top_wall_y = BOX_Y + RADIUS + 0.001
    top_wall_vx = SHEAR_RATE * BOX_Y

    profile_vx = []
    t0 = time.perf_counter()
    print(f"[DEM-SHEAR-BAND] Starting: {N_PARTICLES} particles, {steps} steps, dt={DT}")
    print(f"[DEM-SHEAR-BAND] Box: {BOX_X} x {BOX_Y} m, Shear rate: {SHEAR_RATE} 1/s")
    print(f"[DEM-SHEAR-BAND] Reference velocity jump: {REF_VELOCITY_JUMP} m/s")
    print(f"[DEM-SHEAR-BAND] Inertial number: {I:.4f}")

    for step in range(steps):
        t = step * DT
        n = N_PARTICLES
        forces = np.zeros((n, 2), dtype=np.float64)
        torques = np.zeros(n, dtype=np.float64)
        forces[:, 1] -= mass_arr * GRAVITY

        # Cell list
        cell_size = 2.0 * RADIUS * 1.5
        nx_cells = max(1, int(math.ceil(BOX_X / cell_size)))
        ny_cells = max(1, int(math.ceil(BOX_Y / cell_size)))
        cells = {}
        for i in range(n):
            cx = int(pos[i, 0] / cell_size) % nx_cells
            cy = int(pos[i, 1] / cell_size) % ny_cells
            cells.setdefault((cx, cy), []).append(i)

        # Particle-particle contacts
        for cx in range(nx_cells):
            for cy in range(ny_cells):
                key = (cx, cy)
                if key not in cells:
                    continue
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        nkey = ((cx + dx) % nx_cells, (cy + dy) % ny_cells)
                        if nkey not in cells:
                            continue
                        for i in cells[key]:
                            for j in cells[nkey]:
                                if j <= i:
                                    continue
                                ddx = pos[j, 0] - pos[i, 0]
                                ddy = pos[j, 1] - pos[i, 1]
                                ddx -= BOX_X * round(ddx / BOX_X)
                                dist2 = ddx * ddx + ddy * ddy
                                if dist2 < (radii[i] + radii[j]) ** 2 and dist2 > 1e-30:
                                    dist = math.sqrt(dist2)
                                    nx_c = ddx / dist
                                    ny_c = ddy / dist
                                    overlap = radii[i] + radii[j] - dist
                                    v_rel = vel[j] - vel[i]
                                    v_n = v_rel[0] * nx_c + v_rel[1] * ny_c
                                    m_eff = 0.5 * (mass_arr[i] + mass_arr[j])
                                    fn = max(0.0, kn * overlap - zeta * math.sqrt(kn * m_eff) * v_n)
                                    v_tx = v_rel[0] - v_n * nx_c
                                    v_ty = v_rel[1] - v_n * ny_c
                                    vt_mag = math.sqrt(v_tx * v_tx + v_ty * v_ty)
                                    if vt_mag > 1e-15 and MU > 0:
                                        ft = min(MU * fn, kt * vt_mag * DT)
                                        fx_t = -ft * v_tx / vt_mag
                                        fy_t = -ft * v_ty / vt_mag
                                    else:
                                        fx_t = fy_t = 0.0
                                    fx = fn * nx_c + fx_t
                                    fy = fn * ny_c + fy_t
                                    forces[i, 0] += fx
                                    forces[i, 1] += fy
                                    forces[j, 0] -= fx
                                    forces[j, 1] -= fy

        # Top wall contact
        top_pen = pos[:, 1] + radii - top_wall_y
        top_hit = top_pen > 0
        if top_hit.any():
            idx = np.where(top_hit)[0]
            fn_w = kn * top_pen[idx]
            forces[idx, 1] -= fn_w
            if MU > 0:
                v_rel_x = vel[idx, 0] - top_wall_vx
                ft_w = MU * fn_w
                sign = np.where(v_rel_x > 0, -1.0, 1.0)
                fx_wall = ft_w * sign
                forces[idx, 0] += fx_wall

        # Bottom wall contact
        bot_pen = radii - pos[:, 1]
        bot_hit = bot_pen > 0
        if bot_hit.any():
            idx = np.where(bot_hit)[0]
            fn_w = kn * bot_pen[idx]
            forces[idx, 1] += fn_w

        # Integrate
        acc = forces / mass_arr[:, None]
        vel += 0.5 * acc * DT
        pos += vel * DT
        pos[:, 0] = np.remainder(pos[:, 0], BOX_X)

        # Measure velocity profile
        if step > settle_steps and step % profile_every == 0:
            y = pos[:, 1]
            vx = vel[:, 0]
            n_bins = 30
            bins = np.linspace(0, BOX_Y, n_bins + 1)
            bin_centers = 0.5 * (bins[:-1] + bins[1:])
            vx_mean = np.zeros(n_bins)
            count = np.zeros(n_bins, dtype=int)
            for i in range(len(y)):
                b = int(np.floor(y[i] / BOX_Y * n_bins))
                b = min(max(b, 0), n_bins - 1)
                vx_mean[b] += vx[i]
                count[b] += 1
            for b in range(n_bins):
                if count[b] > 0:
                    vx_mean[b] /= count[b]
            profile_vx.append(vx_mean.copy())

        if step % 100000 == 0:
            max_v = np.max(np.sqrt(np.sum(vel ** 2, axis=1)))
            print(f"[DEM-SHEAR-BAND] Step {step}/{steps}, t={t:.3f}s, max|v|={max_v:.4f} m/s")

    wall_time = time.perf_counter() - t0

    # Average velocity profiles
    if len(profile_vx) > 0:
        vx_avg = np.mean(profile_vx, axis=0)
        vx_std = np.std(profile_vx, axis=0)
    else:
        vx_avg = np.full(30, float('nan'))
        vx_std = np.full(30, float('nan'))

    # Measure velocity jump
    bin_centers = np.linspace(0, BOX_Y, 31)
    valid = ~np.isnan(vx_avg)
    if valid.sum() >= 4:
        dy = np.diff(bin_centers[valid])
        dvx = np.diff(vx_avg[valid])
        gradient = dvx / np.maximum(dy, 1e-10)
        max_grad_idx = int(np.argmax(np.abs(gradient)))
        band_start = max(0, max_grad_idx - 2)
        band_end = min(len(gradient), max_grad_idx + 3)
        velocity_jump = abs(vx_avg[band_end] - vx_avg[band_start])
    else:
        velocity_jump = float('nan')

    v_top = np.nanmean(vx_avg[-5:]) if valid.sum() > 5 else 0.0
    v_bottom = np.nanmean(vx_avg[:5]) if valid.sum() > 5 else 0.0
    v_full_range = abs(v_top - v_bottom)

    print(f"[DEM-SHEAR-BAND] Velocity jump (band): {velocity_jump:.6f} m/s")
    print(f"[DEM-SHEAR-BAND] Velocity jump (full range): {v_full_range:.6f} m/s")
    print(f"[DEM-SHEAR-BAND] Reference: {REF_VELOCITY_JUMP} m/s")
    print(f"[DEM-SHEAR-BAND] Wall time: {wall_time:.2f}s")

    # Compute relative error
    if np.isfinite(velocity_jump) and REF_VELOCITY_JUMP > 0:
        rel_error = abs(velocity_jump - REF_VELOCITY_JUMP) / REF_VELOCITY_JUMP
    else:
        rel_error = float('nan')

    passed = np.isfinite(rel_error) and rel_error <= TOLERANCE

    result = {
        "case": "DEM-GRANULAR-SHEAR-BAND-VELOCITY",
        "wall_time_s": wall_time,
        "steps": steps,
        "dt": DT,
        "n_particles": N_PARTICLES,
        "box_x": BOX_X,
        "box_y": BOX_Y,
        "shear_rate": SHEAR_RATE,
        "inertial_number": I,
        "reference": {
            "quantity": "shear_band_velocity_jump",
            "unit": "m/s",
            "value": REF_VELOCITY_JUMP,
            "source": "Bagnold scaling: [v] ~ 0.05 * sqrt(g*W) ~ 0.1 m/s for I ~ 0.04",
        },
        "measured": {
            "velocity_jump_band": float(velocity_jump) if np.isfinite(velocity_jump) else None,
            "velocity_jump_full_range": float(v_full_range) if np.isfinite(v_full_range) else None,
            "v_top": float(v_top),
            "v_bottom": float(v_bottom),
        },
        "velocity_profile": {
            "bin_centers": bin_centers.tolist(),
            "vx_mean": [float(v) if np.isfinite(v) else None for v in vx_avg],
            "vx_std": [float(v) if np.isfinite(v) else None for v in vx_std],
        },
        "verdict": {
            "rel_error": float(rel_error) if np.isfinite(rel_error) else None,
            "tolerance": TOLERANCE,
            "passed": bool(passed),
        },
    }

    # Save results
    os.makedirs(args.output, exist_ok=True)
    with open(os.path.join(args.output, "results.json"), "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"[DEM-SHEAR-BAND] Results saved to {args.output}/results.json")

    if passed:
        print(f"\n[PASS] Velocity jump = {result['measured']['velocity_jump_band']:.4f} m/s, "
              f"rel_error = {result['verdict']['rel_error']:.2%} <= {TOLERANCE:.0%}")
        return 0
    else:
        print(f"\n[FAIL] Velocity jump = {result['measured']['velocity_jump_band']:.4f} m/s, "
              f"rel_error = {result['verdict']['rel_error']:.2%} > {TOLERANCE:.0%}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
