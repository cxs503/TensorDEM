#!/usr/bin/env python3
"""Pore-scale velocity field slice for DEM-SEEPAGE-KOZENY-CARMAN.

Runs a short D3Q19 LBM through a small DEM packing (fast, for the report
figure) and saves a mid-plane slice of the x-velocity + solid mask.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run import PackingBounceBack, voxelize_packing  # noqa: E402
from tensordem.bedcoupling.packing import make_random_close_packing  # noqa: E402
from tensordem.lbmdem import Lattice, LatticeShape  # noqa: E402


def main() -> None:
    out = Path("artifacts/DEM-SEEPAGE-KOZENY-CARMAN/velocity_slice.png")
    out.parent.mkdir(parents=True, exist_ok=True)

    # small fast packing for the visualisation (not the benchmark measurement)
    n, d_lat, phi, d = 27, 8, 0.40, 0.001
    bed = make_random_close_packing(n, d, phi, seed=20261108)
    L_phys = bed.box_length
    L_lat = int(round(L_phys / d * d_lat))
    eps = voxelize_packing(bed.positions, L_phys, d, d_lat, L_lat)

    lat = Lattice(LatticeShape(L_lat, L_lat, L_lat), tau0=0.8,
                  body_force=(1.0e-6, 0.0, 0.0))
    lat.initialize_velocity((1.0e-6, 0.0, 0.0))
    bb = PackingBounceBack(lat, eps)
    for _ in range(600):
        lat.step(post_collision_hook=bb.apply)

    _, u = lat.macroscopic(lat.f)
    ux = u[..., 0].numpy()  # (L, L, L)
    mid = L_lat // 2
    slice_ux = ux[:, :, mid]
    solid = (eps[:, :, mid].numpy() > 0.5)

    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(slice_ux.T, origin="lower", cmap="viridis",
                   vmin=0, vmax=float(slice_ux.max()))
    ax.contour(solid.T, levels=[0.5], colors="k", linewidths=0.8)
    ax.set_xlabel("x (lattice cells)")
    ax.set_ylabel("y (lattice cells)")
    ax.set_title(f"Pore-scale x-velocity slice (z=mid)\n"
                 f"phi={phi}, {n} particles, d_lat={d_lat}")
    fig.colorbar(im, label="$u_x$ (lattice)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"velocity slice -> {out}")


if __name__ == "__main__":
    main()
