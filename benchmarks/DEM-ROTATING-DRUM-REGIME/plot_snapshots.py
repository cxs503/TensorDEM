#!/usr/bin/env python3
"""m35188: plot the coarse-resolution bed snapshots (report figure 4).

Reads snap_fr*.npz (mini geometry d=5 mm, same R/Fr/dt as production) and
renders the particle cloud + drum shell for each Froude number.
"""
from __future__ import annotations

import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
DOCS = os.path.join(REPO, "docs", "m35188")
os.makedirs(DOCS, exist_ok=True)

R = 0.05
LABELS = {0.005: "Fr = 0.005 (ceasing)", 0.1: "Fr = 0.1 (rolling/cascading)",
          0.5: "Fr = 0.5 (cataracting)"}


def main() -> None:
    snaps = sorted(glob.glob(os.path.join(REPO, "artifacts", "DEM-ROTATING-DRUM-REGIME", "snap_fr*.npz")))
    if len(snaps) < 3:
        raise SystemExit(f"need 3 snapshots, found {len(snaps)}")
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8))
    for ax, path in zip(axes, snaps):
        d = np.load(path)
        pos = d["pos"]
        fr = float(d["fr"][0])
        th = np.linspace(0, 2 * np.pi, 200)
        ax.plot(R * np.cos(th), R * np.sin(th), "k-", lw=1.5)
        ax.plot(pos[:, 0], pos[:, 1], ".", ms=4, color="tab:blue", alpha=0.7)
        ax.set_aspect("equal")
        ax.set_title(LABELS.get(fr, f"Fr = {fr}"), fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("bed structure at three Froude numbers (coarse d = 5 mm illustration;\n"
                 "production points at d = 1 mm, N ~ 2700)", y=1.04, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(DOCS, "snapshots.png"), dpi=140, bbox_inches="tight")
    print("saved", os.path.join(DOCS, "snapshots.png"))


if __name__ == "__main__":
    main()
