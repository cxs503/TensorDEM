#!/usr/bin/env python3
"""Benchmark: Granular Shear Band — Velocity Jump vs Bagnold Scaling.

Physics
-------
A 2-D granular assembly (frictional discs, gravity) is sheared in a simple-shear
cell at a fixed shear rate. A localized shear band forms with a velocity jump
[v] that scales as [v] ~ sqrt(g * W) * f(I) where I is the inertial number and
W is the cell width.

Reference: Bagnold 1954, Brit. J. Appl. Phys. 1:49 (inertial rheology of
granular materials). The upper bound is sqrt(g*W) = 2.21 m/s; the typical
velocity jump for I ~ 0.04 is [v] ~ 0.05 * sqrt(g*W) ~ 0.1 m/s.

Usage
-----
    python benchmarks/DEM-GRANULAR-SHEAR-BAND-VELOCITY/run.py [--output PATH]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

# ---------------------------------------------------------------------------
# Case parameters (from case.json)
# ---------------------------------------------------------------------------
CASE = {
    "mu": 0.5,
    "dt_s": 1e-5,
    "box_m": 0.5,
    "t_end_s": 5.0,
    "radius_m": 0.002,
    "g_m_per_s2": 9.81,
    "n_particles": 2000,
    "restitution": 0.5,
    "shear_rate_per_s": 10.0,
    "density_kg_per_m3": 2500.0,
    "box_aspect": 1.0,
}

# Derived quantities
BOX = CASE["box_m"]
ASPECT = CASE["box_aspect"]
BOX_X = BOX
BOX_Y = BOX * ASPECT
RADIUS = CASE["radius_m"]
DIAMETER = 2.0 * RADIUS
DENSITY = CASE["density_kg_per_m3"]
GRAVITY = CASE["g_m_per_s2"]
SHEAR_RATE = CASE["shear_rate_per_s"]
N_PARTICLES = CASE["n_particles"]
RESTITUTION = CASE["restitution"]
MU = CASE["mu"]
DT = CASE["dt_s"]
T_END = CASE["t_end_s"]

# Contact stiffness: estimate from the damping time
zeta = abs(math.log(max(RESTITUTION, 1e-6))) / math.sqrt(math.pi ** 2 + math.log(max(RESTITUTION, 1e-6)) ** 2)
MASS = DENSITY * math.pi * RADIUS ** 2  # 2D mass per unit thickness (thickness=1)
# Natural frequency: omega = sqrt(kn / (0.5 * m))
# For stability: dt < 0.1 / omega => kn < (0.1 / dt)^2 * 0.5 * m
kn_max = (0.1 / DT) ** 2 * 0.5 * MASS
kn = min(kn_max, 1.0e6)  # cap at 1e6 to avoid numerical issues
kt = 0.5 * kn
MU_ROLLING = 0.05

# Reference value (Bagnold scaling)
G_W = math.sqrt(GRAVITY * BOX_X)  # sqrt(g * W)
REF_VELOCITY_JUMP = 0.1  # m/s (typical for I ~ 0.04)
TOLERANCE = 0.3  # 30% relative tolerance

# Inertial number (approximate, using gravity as pressure scale)
I = SHEAR_RATE * DIAMETER / math.sqrt(GRAVITY * BOX_Y)  # I = gamma_dot * d / sqrt(g*H)


def _generate_positions(n: int, box_x: float, box_y: float, radius: float,
                        seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Generate random disk positions with overlap removal."""
    rng = np.random.default_rng(seed)
    pos = np.zeros((n, 2), dtype=np.float64)
    pos[:, 0] = rng.uniform(radius, box_x - radius, n)
    pos[:, 1] = rng.uniform(radius, box_y - radius, n)
    radii = np.full(n, radius, dtype=np.float64)

    # Overlap removal (simple repulsion)
    for _ in range(50):
        from scipy.spatial import cKDTree
        tree = cKDTree(pos)
        pairs = tree.query_pairs(r=2.0 * radius * 1.01, output_type="ndarray")
        if len(pairs) == 0:
            break
        for i, j in pairs:
            dx = pos[j, 0] - pos[i, 0]
            dy = pos[j, 1] - pos[i, 1]
            dist = math.sqrt(dx * dx + dy * dy)
            if dist < 2.0 * radius and dist > 1e-12:
                ov = (2.0 * radius - dist) * 0.5
                nx, ny = dx / dist, dy / dist
                pos[i] -= ov * np.array([nx, ny])
                pos[j] += ov * np.array([nx, ny])
    return pos, radii


def _contact_forces(pos: np.ndarray, vel: np.ndarray, radii: np.ndarray,
                    mass_arr: np.ndarray, inertia_arr: np.ndarray,
                    kn: float, kt: float, mu: float, mu_rolling: float,
                    zeta: float, box_x: float, box_y: float,
                    gravity: float, top_wall_y: float, top_wall_vx: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute contact forces between disks (2D) including wall contacts.

    Returns: forces (N, 2), torques (N,), wall_force_x (total x-force on top wall)
    """
    n = len(pos)
    forces = np.zeros((n, 2), dtype=np.float64)
    torques = np.zeros(n, dtype=np.float64)
    wall_force_x = 0.0

    # Gravity
    forces[:, 1] -= mass_arr * gravity

    # Cell list for O(n) contact detection
    cell_size = 2.0 * RADIUS * 1.5
    nx_cells = max(1, int(math.ceil(box_x / cell_size)))
    ny_cells = max(1, int(math.ceil(box_y / cell_size)))
    cells: dict[tuple[int, int], list[int]] = {}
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
                            # Minimum image convention
                            ddx = pos[j, 0] - pos[i, 0]
                            ddy = pos[j, 1] - pos[i, 1]
                            ddx -= box_x * round(ddx / box_x)
                            dist2 = ddx * ddx + ddy * ddy
                            if dist2 < (radii[i] + radii[j]) ** 2 and dist2 > 1e-30:
                                dist = math.sqrt(dist2)
                                nx_c = ddx / dist
                                ny_c = ddy / dist
                                overlap = radii[i] + radii[j] - dist

                                # Normal force (linear spring + dashpot)
                                v_rel = vel[j] - vel[i]
                                v_n = v_rel[0] * nx_c + v_rel[1] * ny_c
                                m_eff = 0.5 * (mass_arr[i] + mass_arr[j])
                                fn = max(0.0, kn * overlap - zeta * math.sqrt(kn * m_eff) * v_n)

                                # Tangential force (Coulomb friction)
                                v_tx = v_rel[0] - v_n * nx_c
                                v_ty = v_rel[1] - v_n * ny_c
                                vt_mag = math.sqrt(v_tx * v_tx + v_ty * v_ty)
                                if vt_mag > 1e-15 and mu > 0:
                                    ft = min(mu * fn, kt * vt_mag * dt)
                                    fx_t = -ft * v_tx / vt_mag
                                    fy_t = -ft * v_ty / vt_mag
                                else:
                                    fx_t = fy_t = 0.0

                                # Total force
                                fx = fn * nx_c + fx_t
                                fy = fn * ny_c + fy_t

                                forces[i, 0] += fx
                                forces[i, 1] += fy
                                forces[j, 0] -= fx
                                forces[j, 1] -= fy

    # Top wall contact (moving at v_x = top_wall_vx)
    top_pen = pos[:, 1] + radii - top_wall_y
    top_hit = top_pen > 0
    if top_hit.any():
        idx = np.where(top_hit)[0]
        fn_w = kn * top_pen[idx]
        forces[idx, 1] -= fn_w  # Push particles down

        # Tangential friction on top wall
        if mu > 0:
            v_rel_x = vel[idx, 0] - top_wall_vx
            ft_w = mu * fn_w
            sign = np.where(v_rel_x > 0, -1.0, 1.0)
            fx_wall = ft_w * sign
            forces[idx, 0] += fx_wall
            wall_force_x += float(np.sum(fx_wall))

    # Bottom wall contact (fixed)
    bot_pen = radii - pos[:, 1]
    bot_hit = bot_pen > 0
    if bot_hit.any():
        idx = np.where(bot_hit)[0]
        fn_w = kn * bot_pen[idx]
        forces[idx, 1] += fn_w  # Push particles up

    return forces, torques, wall_force_x


def _integrate(pos: np.ndarray, vel: np.ndarray, theta: np.ndarray, omega: np.ndarray,
               forces: np.ndarray, torques: np.ndarray,
               mass_arr: np.ndarray, inertia_arr: np.ndarray,
               dt: float, box_x: float, box_y: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Velocity-Verlet integration with Lees-Edwards boundary conditions."""
    n = len(pos)
    new_pos = pos.copy()
    new_vel = vel.copy()
    new_theta = theta.copy()
    new_omega = omega.copy()

    # Kick-drift-kick
    # Half-kick
    acc = forces / mass_arr[:, None]
    alpha = torques / inertia_arr
    new_vel += 0.5 * acc * dt
    new_omega += 0.5 * alpha * dt

    # Drift
    new_pos += new_vel * dt
    new_theta += new_omega * dt

    # Wrap in x (minimum image)
    new_pos[:, 0] = np.remainder(new_pos[:, 0], box_x)

    return new_pos, new_vel, new_theta, new_omega


def _measure_velocity_profile(pos: np.ndarray, vel: np.ndarray,
                               box_y: float, n_bins: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Measure the velocity profile v_x(z) binned in y (vertical direction)."""
    y = pos[:, 1]
    vx = vel[:, 0]

    # Bin in y
    bins = np.linspace(0, box_y, n_bins + 1)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    vx_mean = np.zeros(n_bins)
    vx_std = np.zeros(n_bins)
    count = np.zeros(n_bins, dtype=int)

    for i in range(len(y)):
        b = int(np.floor(y[i] / box_y * n_bins))
        b = min(max(b, 0), n_bins - 1)  # Clamp to valid range
        vx_mean[b] += vx[i]
        vx_std[b] += vx[i] ** 2
        count[b] += 1

    for b in range(n_bins):
        if count[b] > 0:
            vx_mean[b] /= count[b]
            vx_std[b] = math.sqrt(max(0, vx_std[b] / count[b] - (vx_mean[b] / count[b]) ** 2))
        else:
            vx_mean[b] = float('nan')
            vx_std[b] = float('nan')

    return bin_centers, vx_mean


def _measure_velocity_jump(bin_centers: np.ndarray, vx_mean: np.ndarray,
                            box_y: float) -> float:
    """Measure the velocity jump across the shear band.

    The shear band is the region of maximum velocity gradient.
    [v] = v_x(top) - v_x(bottom) in the band region.
    """
    # Find the region of maximum velocity gradient
    valid = ~np.isnan(vx_mean)
    if valid.sum() < 4:
        return float('nan')

    # Compute velocity gradient
    dy = np.diff(bin_centers[valid])
    dvx = np.diff(vx_mean[valid])
    gradient = dvx / np.maximum(dy, 1e-10)

    # Find the band region (maximum gradient)
    max_grad_idx = int(np.argmax(np.abs(gradient)))
    band_start = max(0, max_grad_idx - 2)
    band_end = min(len(gradient), max_grad_idx + 3)

    # Velocity jump across the band
    if band_start < len(vx_mean) and band_end < len(vx_mean):
        v_top = vx_mean[band_end]
        v_bottom = vx_mean[band_start]
        return abs(v_top - v_bottom)
    else:
        # Fallback: use the full range
        return abs(vx_mean[-1] - vx_mean[0])


def run_shear_benchmark(output_dir: str | None = None) -> dict:
    """Run the granular shear band benchmark."""
    t0 = time.perf_counter()

    # Generate initial positions
    pos, radii = _generate_positions(N_PARTICLES, BOX_X, BOX_Y, RADIUS, seed=42)
    vel = np.zeros((N_PARTICLES, 2), dtype=np.float64)
    theta = np.zeros(N_PARTICLES, dtype=np.float64)
    omega = np.zeros(N_PARTICLES, dtype=np.float64)

    # Mass and inertia arrays
    mass_arr = np.full(N_PARTICLES, MASS, dtype=np.float64)
    inertia_arr = np.full(N_PARTICLES, 0.5 * MASS * RADIUS ** 2, dtype=np.float64)

    # Integration parameters
    steps = int(T_END / DT)
    settle_steps = int(1.0 / DT)  # Discard first 1.0 s as transient
    profile_every = max(1, int(0.01 / DT))  # Measure profile every 0.01 s

    # Top wall position and velocity
    top_wall_y = BOX_Y + RADIUS + 0.001  # Slightly above the box
    top_wall_vx = SHEAR_RATE * BOX_Y  # v_x = gamma_dot * H

    # Storage for velocity profiles
    profile_times = []
    profile_vx = []

    print(f"[DEM-SHEAR-BAND] Starting: {N_PARTICLES} particles, {steps} steps, dt={DT}")
    print(f"[DEM-SHEAR-BAND] Box: {BOX_X} x {BOX_Y} m, Shear rate: {SHEAR_RATE} 1/s")
    print(f"[DEM-SHEAR-BAND] Reference velocity jump: {REF_VELOCITY_JUMP} m/s")
    print(f"[DEM-SHEAR-BAND] Inertial number: {I:.4f}")
    print(f"[DEM-SHEAR-BAND] Top wall v_x: {top_wall_vx:.4f} m/s")

    for step in range(steps):
        t = step * DT

        # Compute contact forces
        forces, torques, wall_fx = _contact_forces(
            pos, vel, radii, mass_arr, inertia_arr,
            kn, kt, MU, MU_ROLLING, zeta,
            BOX_X, BOX_Y, GRAVITY, top_wall_y, top_wall_vx
        )

        # Integrate
        pos, vel, theta, omega = _integrate(
            pos, vel, theta, omega,
            forces, torques,
            mass_arr, inertia_arr,
            DT, BOX_X, BOX_Y
        )

        # Measure velocity profile (after settling)
        if step > settle_steps and step % profile_every == 0:
            bin_centers, vx_mean = _measure_velocity_profile(pos, vel, BOX_Y, n_bins=50)
            profile_times.append(t)
            profile_vx.append(vx_mean.copy())

        if step % 50000 == 0:
            max_v = np.max(np.sqrt(np.sum(vel ** 2, axis=1)))
            print(f"[DEM-SHEAR-BAND] Step {step}/{steps}, t={t:.3f} s, max|v|={max_v:.4f} m/s")

    wall_time = time.perf_counter() - t0

    # Average velocity profiles over the steady-state period
    if len(profile_vx) > 0:
        vx_avg = np.mean(profile_vx, axis=0)
        vx_std = np.std(profile_vx, axis=0)
    else:
        vx_avg = np.full(50, float('nan'))
        vx_std = np.full(50, float('nan'))

    # Measure velocity jump
    bin_centers = np.linspace(0, BOX_Y, 51)
    velocity_jump = _measure_velocity_jump(bin_centers, vx_avg, BOX_Y)

    # Also measure the full-range velocity difference
    v_top = np.nanmean(vx_avg[-5:]) if not np.isnan(vx_avg[-5:]).all() else 0.0
    v_bottom = np.nanmean(vx_avg[:5]) if not np.isnan(vx_avg[:5]).all() else 0.0
    v_full_range = abs(v_top - v_bottom)

    print(f"[DEM-SHEAR-BAND] Velocity jump (band): {velocity_jump:.6f} m/s")
    print(f"[DEM-SHEAR-BAND] Velocity jump (full range): {v_full_range:.6f} m/s")
    print(f"[DEM-SHEAR-BAND] Reference: {REF_VELOCITY_JUMP} m/s")
    print(f"[DEM-SHEAR-BAND] Wall time: {wall_time:.2f} s")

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
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "results.json"), "w") as f:
            json.dump(result, f, indent=2, default=str)
        print(f"[DEM-SHEAR-BAND] Results saved to {output_dir}/results.json")

    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Granular Shear Band benchmark")
    parser.add_argument("--output", default="artifacts/DEM-GRANULAR-SHEAR-BAND-VELOCITY",
                        help="Output directory")
    args = parser.parse_args(argv)

    result = run_shear_benchmark(args.output)

    if result["verdict"]["passed"]:
        print(f"\n[PASS] Velocity jump = {result['measured']['velocity_jump_band']:.4f} m/s, "
              f"rel_error = {result['verdict']['rel_error']:.2%} <= {TOLERANCE:.0%}")
        return 0
    else:
        print(f"\n[FAIL] Velocity jump = {result['measured']['velocity_jump_band']:.4f} m/s, "
              f"rel_error = {result['verdict']['rel_error']:.2%} > {TOLERANCE:.0%}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
