#!/usr/bin/env python
"""Figures for the DEM-DIRECT-SHEAR-CALIB-V2 report (m33383, R1).

All numbers are read from the run's results.json / per-point artifacts
(zero hand-copy).  Usage:
    python benchmarks/DEM-DIRECT-SHEAR-CALIB-V2/make_figures.py \
        --results artifacts/DEM-DIRECT-SHEAR-CALIB-V2/results.json \
        --artifacts artifacts/DEM-DIRECT-SHEAR-CALIB-V2/artifacts \
        --out artifacts/DEM-DIRECT-SHEAR-CALIB-V2/figures
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TARGET = 0.38
TOL = 0.10
BAND_LO = 0.36
BAND_HI = 0.40


def load(results_path, art_dir):
    res = json.load(open(results_path))
    return res


def headline_rows(res, seed):
    return res["analysis"]["per_seed_headline"][str(seed)]["rows"]


def fig_curve(res, out):
    """mu_macro(mu_p) at 4000 Pa, both seeds, GDR MiDi target band."""
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=90)
    styles = {6107: ("o-", "tab:blue"), 6108: ("s--", "tab:red")}
    for seed in (6107, 6108):
        rows = headline_rows(res, seed)
        mus = [r["mu_p"] for r in rows]
        vals = [r["mu_macro"] for r in rows]
        mk, col = styles[seed]
        ax.plot(mus, vals, mk, color=col, label="seed %d" % seed, lw=1.6, ms=6)
    ax.axhspan(BAND_LO, BAND_HI, color="green", alpha=0.15,
               label="GDR MiDi quasi-static band 0.36-0.40")
    ax.axhline(TARGET, color="green", lw=1.2, ls=":")
    ax.axhspan(TARGET * (1 - TOL), TARGET * (1 + TOL), color="orange", alpha=0.12,
               label="10%% tolerance band")
    ax.set_xlabel("contact friction $\\mu_p$ (ladder)")
    ax.set_ylabel("macroscopic $\\mu_{macro}$ (window: last 50%)")
    ax.set_title("Direct-shear calibration curve at $\\sigma_n$ = 4000 Pa\n"
                 "target $\\mu_{macro}$ = 0.38 (GDR MiDi 2004 / Jop 2006)")
    ax.set_xticks([0.2, 0.3, 0.4, 0.5, 0.6])
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig1_mu_curve.png"))
    plt.close(fig)


def fig_window(res, out):
    """Window-sensitivity: mu(W) vs W for the closest rung, both seeds."""
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=90)
    best = res["analysis"]["closest_approach"]
    mu_p = best["mu_p"]
    for seed in (6107, 6108):
        rows = headline_rows(res, seed)
        row = next(r for r in rows if r["mu_p"] == mu_p)
        wt = row["window_table"]
        ws = sorted(int(k) for k in wt)
        ax.plot(ws, [wt[str(w)] for w in ws], "o-", lw=1.6, ms=6,
                label="seed %d, $\\mu_p$ = %.1f" % (seed, mu_p))
    ax.axhspan(BAND_LO, BAND_HI, color="green", alpha=0.15)
    ax.axhline(TARGET, color="green", lw=1.2, ls=":")
    ax.set_xlabel("averaging window W (last W% of strain history)")
    ax.set_ylabel("$\\mu(W)$ = mean($\\tau$)/mean($\\sigma_n$)")
    ax.set_title("Window sensitivity at the closest rung $\\mu_p$ = %.1f"
                 % mu_p)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig2_window.png"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--artifacts", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    res = load(args.results, args.artifacts)
    fig_curve(res, args.out)
    fig_window(res, args.out)
    print("figures written to %s" % args.out)


if __name__ == "__main__":
    main()
