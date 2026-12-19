#!/usr/bin/env python3
"""Controlled probe for the vibrating-bed benchmark boundary condition."""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from tensordem.granular2d.engine import DiskConfig, DiskSystem, box_walls  # noqa: E402


def generate(n: int, box: float, radius: float, seed: int = 42):
    rng = np.random.default_rng(seed)
    pos = np.zeros((n, 2))
    count = 0
    while count < n:
        p = rng.uniform(radius, box - radius, 2)
        if count and np.any(np.linalg.norm(pos[:count] - p, axis=1) < 2 * radius):
            continue
        pos[count] = p
        count += 1
    return pos, np.full(n, radius)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=["velocity_only", "moving_all", "moving_bottom"],
        required=True,
    )
    ap.add_argument("--n", type=int, default=750)
    ap.add_argument("--box", type=float, default=0.5)
    ap.add_argument("--t-end", type=float, default=2.0)
    ap.add_argument("--settle", type=float, default=0.5)
    ap.add_argument("--amplitude", type=float, default=0.005)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    dt = 1.0e-5
    omega = 20.0
    gravity = 9.81
    cfg = DiskConfig(
        kn=8.0e3,
        kt_ratio=0.5,
        zeta=0.5,
        mu=0.5,
        mu_rolling=0.05,
        density=917.0,
        thickness=0.03,
        gravity=(0.0, -gravity),
        dt=dt,
    )
    base = box_walls(args.box, args.box, bottom=True, top=True, left=True, right=True)
    walls = base.copy()
    wall_velocity = np.zeros((len(walls), 2))
    pos, radii = generate(args.n, args.box, 0.002)
    system = DiskSystem(pos, radii, cfg, walls=walls, wall_velocity=wall_velocity)
    rng = np.random.default_rng(43)
    system.vel[:, 0] = rng.uniform(-0.001, 0.001, args.n)

    started = time.time()
    for _ in range(int(args.settle / dt)):
        system.step()
    settle_wall = time.time() - started

    n_steps = int((args.t_end - args.settle) / dt)
    warmup = n_steps // 2
    samples: list[float] = []
    profile_sum = np.zeros(20)
    profile_n = np.zeros(20)
    max_vx = 0.0
    max_vy = 0.0
    for step in range(n_steps):
        t = system.time
        dy = args.amplitude * math.sin(omega * t)
        vy = args.amplitude * omega * math.cos(omega * t)
        if args.mode == "moving_all":
            walls[:, :, 1] = base[:, :, 1] + dy
            wall_velocity[:, 1] = vy
        elif args.mode == "moving_bottom":
            walls[0, :, 1] = base[0, :, 1] + dy
            wall_velocity[0, 1] = vy
        else:
            wall_velocity[0, 1] = vy
        system.wall_velocity = wall_velocity
        system.step()
        if step % 100 == 0:
            max_vx = max(max_vx, float(np.max(np.abs(system.vel[:, 0]))))
            max_vy = max(max_vy, float(np.max(np.abs(system.vel[:, 1]))))
            if step > warmup:
                samples.append(float(np.mean(np.abs(system.vel[:, 0]))))
                edges = np.linspace(0.0, args.box, 21)
                for b in range(20):
                    sel = (system.pos[:, 0] >= edges[b]) & (
                        system.pos[:, 0] < edges[b + 1]
                    )
                    if np.any(sel):
                        profile_sum[b] += float(system.vel[sel, 0].sum())
                        profile_n[b] += int(sel.sum())
        if step and step % 100000 == 0:
            print(
                f"{args.mode}: step={step} t={system.time:.3f} mean|vx|={np.mean(np.abs(system.vel[:, 0])):.6g}",
                flush=True,
            )

    profile = np.divide(
        profile_sum, profile_n, out=np.zeros_like(profile_sum), where=profile_n > 0
    )
    result = {
        "mode": args.mode,
        "n": args.n,
        "box": args.box,
        "t_end": args.t_end,
        "settle": args.settle,
        "amplitude": args.amplitude,
        "gamma": omega**2 * args.amplitude / gravity,
        "v_conv": float(np.mean(samples)) if samples else 0.0,
        "coherent_roll_amp": float(np.max(np.abs(profile))),
        "max_vx": max_vx,
        "max_vy": max_vy,
        "bed_y_range": [float(system.pos[:, 1].min()), float(system.pos[:, 1].max())],
        "wall_time_s": time.time() - started,
        "settle_wall_s": settle_wall,
        "samples": len(samples),
        "vx_profile": profile.tolist(),
    }
    out = pathlib.Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
