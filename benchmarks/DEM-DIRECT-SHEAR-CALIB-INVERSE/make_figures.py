#!/usr/bin/env python
"""Figures for the DEM-DIRECT-SHEAR-CALIB-INVERSE report (m30559, R2).

All numbers are read from the run's results.json / per-point artifacts
(zero hand-copy).  Usage:
    python benchmarks/DEM-DIRECT-SHEAR-CALIB-INVERSE/make_figures.py \
        --results artifacts/DEM-DIRECT-SHEAR-CALIB-INVERSE/results.json \
        --artifacts artifacts/DEM-DIRECT-SHEAR-CALIB-INVERSE/artifacts \
        --out artifacts/DEM-DIRECT-SHEAR-CALIB-INVERSE/figures
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TARGET = 0.50
TOL = 0.10


def load(results_path, art_dir):
    res = json.load(open(results_path))
    pts = {p["tag"]: p for p in res["points"]}
    return res, pts


def headline_rows(res, seed):
    return res["analysis"]["per_seed_headline"][str(seed)]["rows"] \
        if str(seed) in res["analysis"]["per_seed_headline"] else \
        res["analysis"]["per_seed_headline"][seed]["rows"]


def fig_curve(res, out):
    """mu_macro(mu_p) at 4000 Pa, both seeds, target band."""
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=90)
    styles = {6107: ("o-", "tab:blue"), 6108: ("s--", "tab:red")}
    for seed in (6107, 6108):
        rows = headline_rows(res, seed)
        mus = [r["mu_p"] for r in rows]
        vals = [r["mu_macro"] for r in rows]
        mk, col = styles[seed]
        ax.plot(mus, vals, mk, color=col, label="seed %d" % seed, lw=1.6, ms=6)
    ax.axhspan(TARGET * (1 - TOL), TARGET * (1 + TOL), color="green", alpha=0.15,
               label="target band 0.45-0.55")
    ax.axhline(TARGET, color="green", lw=1.0, ls=":")
    ax.axhline(0.38, color="gray", lw=1.0, ls="-.")
    ax.text(0.31, 0.385, "literature anchor 0.38 (cross-check only)",
            fontsize=8, color="gray")
    ax.set_xlabel("contact friction $\\mu_p$ (ladder)")
    ax.set_ylabel("macroscopic $\\mu_{macro}$ (window: last 50%)")
    ax.set_title("Inverse calibration curve at $\\sigma_n$ = 4000 Pa\n"
                 "target $\\mu_{macro}$ = 0.50 (registered GAP-DEM-FRICTION)")
    ax.set_xticks([0.3, 0.5, 0.7, 0.9, 1.1])
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig1_mu_curve.png"))
    plt.close(fig)


def fig_ladder(res, out):
    """Stress ladder: mu_macro vs sigma_n per mu_p, both seeds."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=90, sharey=True)
    for ax, seed in zip(axes, (6107, 6108)):
        table = [r for r in res["analysis"]["stress_ladder_table"]
                 if r["seed"] == seed]
        for mu_p in sorted({r["mu_p"] for r in table}):
            rows = sorted((r for r in table if r["mu_p"] == mu_p),
                          key=lambda r: r["sigma_target_pa"])
            ax.plot([r["sigma_target_pa"] for r in rows],
                    [r["mu_macro"] for r in rows], "o-", lw=1.4, ms=5,
                    label="$\\mu_p$ = %.1f" % mu_p)
        ax.axhspan(TARGET * (1 - TOL), TARGET * (1 + TOL), color="green",
                   alpha=0.15)
        ax.set_xscale("log")
        ax.set_xticks([2000, 4000, 8000])
        ax.get_xticklabels()[1].set_fontweight("bold")
        ax.set_xlabel("$\\sigma_n$ (Pa, log scale; bold = headline 4000)")
        ax.set_title("seed %d" % seed)
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("macroscopic $\\mu_{macro}$ (window: last 50%)")
    axes[1].legend(fontsize=8, ncol=2)
    fig.suptitle("Normal-stress ladder, $\\mu_{macro}(\\sigma_n)$ per "
                 "$\\mu_p$ (green band = target 0.50 $\\pm$ 10%)", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig2_stress_ladder.png"),
                bbox_inches="tight")
    plt.close(fig)


def fig_windows(res, pts, out):
    """Window sensitivity mu(W) for the closest-approach mu_p, both seeds."""
    best = res["analysis"]["closest_approach"]
    mu_p = best["mu_p"]
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=90)
    for seed, col in ((6107, "tab:blue"), (6108, "tab:red")):
        tag = "s%d_mu%.1f_sigma4000" % (seed, mu_p)
        lv = pts[tag]["level"]
        wt = lv["window_table"]
        ws = [int(w) for w in ("20", "30", "50", "70", "90", "100")]
        ax.plot(ws, [wt[str(w)] for w in ws], "o-", color=col, lw=1.6, ms=6,
                label="seed %d" % seed)
    ax.axhspan(TARGET * (1 - TOL), TARGET * (1 + TOL), color="green",
               alpha=0.15)
    ax.axvline(50, color="k", lw=0.8, ls=":")
    ax.text(50.5, ax.get_ylim()[0] + 0.01, "pre-declared window 50%",
            fontsize=8)
    ax.set_xlabel("averaging window: last W% of the strain history")
    ax.set_ylabel("$\\mu_{macro}(W)$")
    ax.set_title("Window sensitivity at $\\mu_p$ = %.1f, $\\sigma_n$ = 4000 Pa\n"
                 "(closest approach to the target; G4 gate: $\\leq$10%% off "
                 "the 50%% window)" % mu_p)
    ax.set_xticks([20, 30, 50, 70, 90, 100])
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig3_window_sensitivity.png"))
    plt.close(fig)


def fig_heatmap(res, out):
    """mu_macro heatmap over the (mu_p x sigma_n) grid, both seeds."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=90, sharey=True)
    sigmas = [2000.0, 4000.0, 8000.0]
    mus = [0.3, 0.5, 0.7, 0.9, 1.1]
    for ax, seed in zip(axes, (6107, 6108)):
        table = { (r["mu_p"], r["sigma_target_pa"]): r
                  for r in res["analysis"]["stress_ladder_table"]
                  if r["seed"] == seed }
        grid = np.full((len(mus), len(sigmas)), np.nan)
        for i, mu in enumerate(mus):
            for j, sg in enumerate(sigmas):
                r = table.get((mu, sg))
                grid[i, j] = r["mu_macro"] if r else np.nan
        im = ax.imshow(grid, aspect="auto", origin="lower", cmap="viridis",
                       vmin=0.2, vmax=0.6)
        ax.set_xticks(range(len(sigmas)))
        ax.set_xticklabels(["%.0f" % s for s in sigmas])
        ax.set_yticks(range(len(mus)))
        ax.set_yticklabels(["%.1f" % m for m in mus])
        for i in range(len(mus)):
            for j in range(len(sigmas)):
                v = grid[i, j]
                if v == v:
                    ax.text(j, i, "%.3f" % v, ha="center", va="center",
                            fontsize=8, color="w")
        ax.set_xlabel("$\\sigma_n$ (Pa; middle = headline 4000)")
        ax.set_title("seed %d" % seed)
        fig.colorbar(im, ax=ax, label="$\\mu_{macro}$ (window 50%)")
    axes[0].set_ylabel("$\\mu_p$ (ladder)")
    fig.suptitle("Stress-ladder table: $\\mu_{macro}(\\mu_p, \\sigma_n)$ "
                 "(target 0.50, band 0.45-0.55)", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig4_ladder_heatmap.png"),
                bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res, pts = load(a.results, a.artifacts)
    fig_curve(res, a.out)
    fig_ladder(res, a.out)
    fig_windows(res, pts, a.out)
    fig_heatmap(res, a.out)
    print("figures written to", a.out)


if __name__ == "__main__":
    main()
