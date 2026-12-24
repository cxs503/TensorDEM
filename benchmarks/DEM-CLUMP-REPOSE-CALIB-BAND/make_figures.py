#!/usr/bin/env python3
"""Generate the CALIB-BAND figure: repose angle vs mu_roll sweep.

Reads the merged results.json (written by merge_shards.py) and produces:
  * fig_sweep.png  -- repose angle (spec upper-2/3 flank + repo cross-check)
    vs mu_roll, with the Ai et al. 2011 clump band [25, 35] deg shaded;
  * fig_pile.png   -- final pile cross-section (|x|-z and r-z envelopes) for
    the best-reaching mu_roll point (or the highest-mu_roll point if none
    reaches the band).

Usage::

    python3 benchmarks/DEM-CLUMP-REPOSE-CALIB-BAND/make_figures.py \
        --results artifacts/DEM-CLUMP-REPOSE-CALIB-BAND/results.json \
        --out artifacts/DEM-CLUMP-REPOSE-CALIB-BAND
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BAND = (25.0, 35.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default="artifacts/DEM-CLUMP-REPOSE-CALIB-BAND")
    args = ap.parse_args()

    d = json.loads(Path(args.results).read_text())
    rows = sorted(d["rows"], key=lambda r: r["mu_roll"])
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- fig 1: sweep ---------------------------------------------------- #
    mu = [r["mu_roll"] for r in rows]
    ang_spec = [r["angle_deg"] for r in rows]
    ang_repo = [r["angle_profile_deg"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.axhspan(BAND[0], BAND[1], color="green", alpha=0.15,
               label="Ai et al. 2011 clump band [25, 35] deg")
    ax.plot(mu, ang_spec, "o-", color="tab:blue", label="spec upper-2/3 flank")
    ax.plot(mu, ang_repo, "s--", color="tab:orange",
            label="repo measure_repose_angle (cross-check)")
    ax.set_xlabel("rolling-resistance coefficient $\\mu_{roll}$ [-]")
    ax.set_ylabel("repose angle [deg]")
    ax.set_title("DEM-CLUMP-REPOSE-CALIB-BAND: mu_roll sweep (200 clumps, "
                 "seed 20261224)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_sweep.png", dpi=150)
    plt.close(fig)

    # ---- fig 2: pile cross-section for the best/highest point ------------- #
    # pick the point with angle closest to the band centre (or highest mu_roll)
    best = None
    for r in rows:
        a = r["angle_deg"]
        if a is not None and BAND[0] <= a <= BAND[1]:
            if best is None or abs(a - 30.0) < abs(best["angle_deg"] - 30.0):
                best = r
    if best is None and rows:
        best = max(rows, key=lambda r: (r["mu_roll"] if r["angle_deg"] is not None else -1))
    if best is None or "positions" not in best:
        print("no positions saved in results; skipping pile figure", flush=True)
        return

    P = np.asarray(best["positions"], dtype=float)
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    z = z - z.min()
    r = np.hypot(x, y)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    # |x|-z envelope
    ax = axes[0]
    ax.scatter(np.abs(x), z, s=8, alpha=0.5, color="tab:blue")
    ax.set_xlabel("|x| [m]"); ax.set_ylabel("z [m]")
    ax.set_title(f"|x|-z slice (mu_roll={best['mu_roll']})")
    # r-z envelope
    ax = axes[1]
    ax.scatter(r, z, s=8, alpha=0.5, color="tab:green")
    ax.set_xlabel("r = hypot(x,y) [m]"); ax.set_ylabel("z [m]")
    ax.set_title(f"radial profile (mu_roll={best['mu_roll']})")
    for a in axes:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_pile.png", dpi=150)
    plt.close(fig)
    print(f"figures written to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
