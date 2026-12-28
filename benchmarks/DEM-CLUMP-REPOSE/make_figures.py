#!/usr/bin/env python3
"""Generate report figures for DEM-CLUMP-REPOSE from results.json +
positions.npz (no hand-typed numbers). Handles the clump explosion
(failure mode) by showing a top-view spread, and the stable sphere pile."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def main() -> None:
    res = json.loads((HERE / "results.json").read_text())
    pos = np.load(HERE / "positions.npz")
    clump = pos["clump"]
    sphere = pos["sphere"]

    clump_angle = res["clump"]["angle_profile_deg"]
    sphere_angle = res["sphere"]["angle_profile_deg"]
    ref_c = res["ref"]["repose_angle_clump"]
    ref_s = res["ref"]["repose_angle_sphere"]
    clump_quiesced = res["clump"]["quiesced"]
    sphere_quiesced = res["sphere"]["quiesced"]

    # ---- Fig 1: sphere pile (x-z) + clump explosion (x-y top view) -------- #
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))

    # sphere: x-z projection of the settled pile
    ax = axes[0]
    x, z = sphere[:, 0], sphere[:, 2]
    sc = ax.scatter(x, z, c=z, cmap="viridis", s=4, alpha=0.8)
    ax.set_title(f"sphere baseline (stable)\nn={len(sphere)}, "
                 f"angle={sphere_angle:.1f} deg, quiesced={sphere_quiesced}")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("z [m]")
    ax.set_aspect("equal", adjustable="datalim")
    if sphere_angle is not None:
        rmax = float(np.abs(x).max())
        th = math.radians(sphere_angle)
        ax.plot([0, rmax], [0, rmax * math.tan(th)], "r--", lw=1.5,
                label=f"flank {sphere_angle:.1f} deg")
        ax.legend(loc="upper right", fontsize=8)
    fig.colorbar(sc, ax=ax, label="z [m]")

    # clump: x-y top view to show the explosion spread
    ax = axes[1]
    cx, cy = clump[:, 0], clump[:, 1]
    sc2 = ax.scatter(cx, cy, c=np.abs(cy), cmap="magma", s=3, alpha=0.7)
    ax.set_title(f"dumbbell clump (EXPLODED)\nn={len(clump)}, "
                 f"quiesced={clump_quiesced}, |y|max={np.abs(cy).max():.1f} m")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal", adjustable="datalim")
    fig.colorbar(sc2, ax=ax, label="|y| [m]")

    fig.suptitle("DEM-CLUMP-REPOSE (m35698 R1): sphere pile (stable) vs "
                 "clump explosion (failure mode)", y=1.02)
    fig.tight_layout()
    fig.savefig(HERE / "fig_pile.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # ---- Fig 2: angle comparison vs references ---------------------------- #
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    labels = ["clump\n(dumbbell)", "sphere\n(baseline)"]
    got = [clump_angle, sphere_angle]
    refs = [ref_c, ref_s]
    x = np.arange(2)
    w = 0.36
    ax.bar(x - w / 2, [g if g is not None else 0 for g in got], w,
           label="TensorDEM (this work)", color="#2a788e")
    ax.bar(x + w / 2, refs, w, label="reference", color="#c0392b", alpha=0.85)
    for xi, g, r in zip(x, got, refs):
        ax.text(xi - w / 2, (g if g is not None else 0) + 0.4,
                f"{g:.1f}" if g is not None else "n/a\n(exploded)",
                ha="center", fontsize=8)
        ax.text(xi + w / 2, r + 0.4, f"{r:.1f}", ha="center", fontsize=9)
    ax.axhspan(ref_c * 0.8, ref_c * 1.2, color="#2a788e", alpha=0.12)
    ax.text(1.45, ref_c * 1.2 + 0.3, "clump tol band\n[24, 36] deg",
            fontsize=8, ha="center", color="#2a788e")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("repose angle [deg]")
    ax.set_ylim(0, max(refs) * 1.35)
    ax.set_title("Repose angle: TensorDEM vs reference")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "fig_angle_compare.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("figures written: fig_pile.png, fig_angle_compare.png")


if __name__ == "__main__":
    main()
