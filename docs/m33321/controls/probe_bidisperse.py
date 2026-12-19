#!/usr/bin/env python3
"""Controlled probe of the validated BidisperseBed driven-floor path."""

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
from tensordem.granular2d.engine import DiskConfig  # noqa: E402
from tensordem.segregation.bed2d import BidisperseBed, channel_walls  # noqa: E402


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


def generate_hex(n: int, box: float, radius: float):
    dx = 2.0 * radius * 1.001
    dy = math.sqrt(3.0) * radius * 1.001
    pos = np.zeros((n, 2))
    count = 0
    row = 0
    while count < n:
        y = radius + row * dy
        offset = 0.5 * dx if row % 2 else 0.0
        x = radius + offset
        while x <= box - radius and count < n:
            pos[count] = (x, y)
            count += 1
            x += dx
        row += 1
    return pos, np.full(n, radius)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=750)
    ap.add_argument("--packing", choices=["random", "hex"], default="random")
    ap.add_argument("--box", type=float, default=0.5)
    ap.add_argument("--t-end", type=float, default=2.0)
    ap.add_argument("--settle", type=float, default=0.5)
    ap.add_argument("--amplitude", type=float, default=0.005)
    ap.add_argument("--restitution", type=float, default=0.5)
    ap.add_argument("--rolling", type=float, default=0.05)
    ap.add_argument("--output", required=True)
    ap.add_argument("--no-check", action="store_true")
    args = ap.parse_args()

    dt = 1.0e-5
    omega = 20.0
    gravity = 9.81
    log_e = math.log(args.restitution)
    zeta = -log_e / math.sqrt(math.pi**2 + log_e**2)
    cfg = DiskConfig(
        kn=8.0e3,
        kt_ratio=0.5,
        zeta=zeta,
        mu=0.5,
        mu_rolling=args.rolling,
        density=917.0,
        thickness=0.03,
        gravity=(0.0, -gravity),
        dt=dt,
    )
    walls, _, _ = channel_walls(args.box, args.box, margin=args.amplitude)
    pos, radii = (
        generate_hex(args.n, args.box, 0.002)
        if args.packing == "hex"
        else generate(args.n, args.box, 0.002)
    )
    system = BidisperseBed(pos, radii, np.zeros(args.n, dtype=bool), cfg, walls=walls)
    rng = np.random.default_rng(43)
    system.vel[:, 0] = rng.uniform(-0.001, 0.001, args.n)

    started = time.time()
    for _ in range(int(args.settle / dt)):
        system.step(check=not args.no_check)
    settle_wall = time.time() - started
    system.time = 0.0
    system.set_vibration(amplitude=args.amplitude, frequency=omega)

    n_steps = int((args.t_end - args.settle) / dt)
    warmup = n_steps // 2
    samples: list[float] = []
    profile_sum = np.zeros(20)
    profile_n = np.zeros(20)
    max_vx = 0.0
    max_vy = 0.0
    for step in range(n_steps):
        system.step(check=not args.no_check)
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
        if step and step % 10000 == 0:
            print(
                f"bidisperse: step={step} t={system.time:.3f} "
                f"mean|vx|={np.mean(np.abs(system.vel[:, 0])):.6g} "
                f"x=[{system.pos[:, 0].min():.4g},{system.pos[:, 0].max():.4g}] "
                f"y=[{system.pos[:, 1].min():.4g},{system.pos[:, 1].max():.4g}] "
                f"vmax={np.max(np.linalg.norm(system.vel, axis=1)):.4g}",
                flush=True,
            )
        if not np.isfinite(system.pos).all() or not np.isfinite(system.vel).all():
            print(f"NONFINITE at step {step}", flush=True)
            break

    profile = np.divide(
        profile_sum, profile_n, out=np.zeros_like(profile_sum), where=profile_n > 0
    )
    result = {
        "model": "BidisperseBed",
        "n": args.n,
        "packing": args.packing,
        "box": args.box,
        "t_end": args.t_end,
        "settle": args.settle,
        "amplitude": args.amplitude,
        "restitution": args.restitution,
        "zeta": zeta,
        "mu_rolling": args.rolling,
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
