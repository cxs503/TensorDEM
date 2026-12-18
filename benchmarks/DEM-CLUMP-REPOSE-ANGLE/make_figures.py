#!/usr/bin/env python3
"""Generate report figures for DEM-CLUMP-REPOSE-ANGLE (R3, m32728).

Reads ``results.json`` (written by run.py) and produces:
1. fig_pile_silhouette.png  -- real clump vs sphere pile silhouette (|x|, z)
   scatter + upper-envelope fit line (the measured repose angle).
2. fig_repose_comparison.png -- measured angles vs literature band (bar + band),
   with R1/R2 history for context.

Run::

    PYTHONPATH=src python3 benchmarks/DEM-CLUMP-REPOSE-ANGLE/make_figures.py \
        --results benchmarks/DEM-CLUMP-REPOSE-ANGLE/results.json \
        --out benchmarks/DEM-CLUMP-REPOSE-ANGLE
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

REF = {"clump": 30.0, "sphere": 22.0}
BAND = {"clump": (25.0, 35.0), "sphere": (20.0, 24.0)}
# R1/R2 history (from the archived verdicts) for the comparison figure
HISTORY = {
    "R1 (m32468)": {"clump": 7.91, "sphere": 0.09},
    "R2 (m32668)": {"clump": 9.71, "sphere": 0.09},
}


def _envelope(sil: np.ndarray, n_bins: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Upper envelope of the (|x|, z) point cloud (max z per radial bin)."""
    r = sil[:, 0]
    z = sil[:, 1]
    r_max = r.max()
    edges = np.linspace(0.0, r_max, n_bins + 1)
    cx, cz = [], []
    for k in range(n_bins):
        m = (r >= edges[k]) & (r < edges[k + 1])
        if np.any(m):
            cx.append(0.5 * (edges[k] + edges[k + 1]))
            cz.append(z[m].max())
    return np.asarray(cx), np.asarray(cz)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=str, required=True)
    ap.add_argument("--out", type=str, default=str(Path(__file__).parent))
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = json.loads(Path(args.results).read_text())
    agg = results["aggregate"]

    # ---- figure 1: real pile silhouette ---------------------------------- #
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
    for i, shape in enumerate(("clump", "sphere")):
        run = results["runs"][shape]["seed0"]
        sil = np.asarray(run["silhouette"])
        ang = agg[shape]["angle_profile_deg"]
        ax[i].scatter(sil[:, 0], sil[:, 1], s=4, alpha=0.35,
                     color="tab:blue" if shape == "clump" else "tab:orange",
                     label="particle centres")
        cx, cz = _envelope(sil)
        ax[i].plot(cx, cz, "k-", lw=1.5, label="upper envelope")
        # fit line over the flank (10-92% of radius, above 8% of peak)
        r_max = sil[:, 0].max()
        z_peak = sil[:, 1].max()
        sel = (cx >= 0.10 * r_max) & (cx <= 0.92 * r_max) & (cz > 0.08 * z_peak)
        if sel.sum() >= 3:
            coef = np.polyfit(cx[sel], cz[sel], 1)
            xs = np.linspace(cx[sel].min(), cx[sel].max(), 50)
            ax[i].plot(xs, np.polyval(coef, xs), "r--", lw=1.5,
                       label=f"fit {math.degrees(math.atan(-coef[0])):.1f} deg")
        ax[i].set_title(f"{shape}: {ang:.1f} deg (ref {REF[shape]:.0f})"
                        if np.isfinite(ang) else f"{shape}: no flank")
        ax[i].set_xlabel("|x| (m)")
        ax[i].set_ylabel("z (m)")
        ax[i].legend(fontsize=8)
        ax[i].set_xlim(0, r_max * 1.05)
        ax[i].set_ylim(0, z_peak * 1.15)
    fig.suptitle("R3 shape-independent release: real pile silhouettes (n=200, seed 0)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_pile_silhouette.png", dpi=150)

    # ---- figure 2: repose comparison with history ------------------------- #
    fig, ax = plt.subplots(figsize=(7, 4.5))
    shapes = ("clump", "sphere")
    colors = ["tab:blue", "tab:orange"]
    x = np.arange(len(shapes))
    r3 = [agg[s]["angle_profile_deg"] if np.isfinite(agg[s]["angle_profile_deg"]) else 0.0
          for s in shapes]
    ax.bar(x, r3, color=colors, alpha=0.8, width=0.5, label="R3 (this run)")
    for i, s in enumerate(shapes):
        lo, hi = BAND[s]
        ax.axhspan(lo, hi, xmin=(i - 0.35) / 2, xmax=(i + 0.35) / 2,
                   color=colors[i], alpha=0.18, label=f"{s} lit. band")
        ax.plot([i], [REF[s]], "k*", ms=14, label=f"{s} ref {REF[s]:.0f} deg")
        # history markers
        for j, (label, hist) in enumerate(HISTORY.items()):
            ax.plot(i + 0.18 * (j + 1), hist[s], "k^", ms=6, alpha=0.6)
        ax.text(i + 0.18, -2.2, "R1", fontsize=7, ha="center")
        ax.text(i + 0.36, -2.2, "R2", fontsize=7, ha="center")
    ax.set_xticks(x)
    ax.set_xticklabels(shapes)
    ax.set_ylabel("repose angle (deg)")
    ax.set_ylim(0, 40)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Clump vs spherical baseline repose angle (R1/R2 history + R3)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_repose_comparison.png", dpi=150)

    print(f"wrote {out_dir / 'fig_pile_silhouette.png'} and "
          f"{out_dir / 'fig_repose_comparison.png'}")


if __name__ == "__main__":
    main()
