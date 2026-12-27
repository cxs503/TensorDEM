#!/usr/bin/env python
"""Generate report figures for DEM-CLUMP-DIRECT-SHEAR (m35562).

Reads the ladder artifacts (out_full/artifacts/*.json + verdict.json) and writes
PNG figures:
  fig1_calibration.png   mu_macro/mu_p vs mu_p (clump ladder) vs the sphere
                         direct-shear baseline (0.839 at mu_p=0.5) and the
                         Yoon-2007 calibration identity (ref 1.0, 10% band).
  fig2_tau_strain.png     tau vs shear strain for the headline point
                         (approach to the critical state).
  fig3_sigma.png          mu_macro vs sigma_n at mu_p=0.5 (stress sensitivity).
  fig4_shear_band.png     final bed state of the headline point, clumps coloured
                         by |v| (shear-band field plot).

Usage:
    python benchmarks/DEM-CLUMP-DIRECT-SHEAR/make_figures.py --out-dir out_full
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

HERE = os.path.abspath(os.path.dirname(__file__))

# sphere direct-shear baseline (same box, 390 spheres, mu_p=0.5, sigma_n=4000):
# mu_macro = 0.4193 -> ratio 0.839 (failed the 10% gate at 10.3%)
SPHERE_RATIO = 0.4193 / 0.5


def load_ladder(out_dir):
    art = os.path.join(out_dir, "artifacts")
    recs = {}
    for f in sorted(glob.glob(os.path.join(art, "mu*.json"))):
        with open(f) as fh:
            d = json.load(fh)
        recs[d["tag"]] = d
    with open(os.path.join(out_dir, "verdict.json")) as fh:
        verdict = json.load(fh)
    return recs, verdict


def fig1_calibration(recs, verdict, path):
    """mu_macro/mu_p vs mu_p (clump) vs sphere baseline + ref identity."""
    mu_p_list, ratio_list = [], []
    for tag, d in recs.items():
        if d["case"]["sigma_target_pa"] == 4000.0:
            mu_p_list.append(d["case"]["mu_p"])
            ratio_list.append(d["level"]["mu_over_mu_p"])
    order = np.argsort(mu_p_list)
    mu_p_list = [mu_p_list[i] for i in order]
    ratio_list = [ratio_list[i] for i in order]

    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=90)
    ax.axhspan(0.9, 1.1, color="green", alpha=0.12, label="10% tolerance band")
    ax.axhline(1.0, color="green", lw=1.2, ls="--",
               label="calibration identity (Yoon 2007): ratio = 1")
    ax.plot(mu_p_list, ratio_list, "o-", color="tab:blue", lw=2, ms=8,
            label="clump (this work, 2-sphere dumbbell)")
    ax.plot([0.5], [SPHERE_RATIO], "s", color="tab:red", ms=10,
            label="sphere baseline (0.839, failed 10.3%)")
    ax.set_xlabel("target particle friction  $\\mu_p$  [-]")
    ax.set_ylabel("measured  $\\mu_{macro}/\\mu_p$  [-]")
    ax.set_title("Direct-shear calibration: clump vs sphere")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig2_tau_strain(recs, path):
    """tau vs shear strain for the headline point (mu_p=0.5, sigma=4000)."""
    d = recs.get("mu0.5_sigma4000")
    if d is None or "history" not in d:
        return
    tau = np.asarray(d["history"]["tau"])
    disp = np.asarray(d["history"]["disp"])
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=90)
    ax.plot(disp, tau, "-", color="tab:blue", lw=1.6, label="tau (platen)")
    ax.axhline(d["level"]["tau_pa"], color="tab:blue", ls="--", lw=1,
               label="steady-window mean = %.0f Pa" % d["level"]["tau_pa"])
    ax.set_xlabel("engineering shear strain  $\\gamma$  [-]")
    ax.set_ylabel("shear stress  $\\tau$  [Pa]")
    ax.set_title("Headline point: approach to the critical state")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig3_sigma(recs, path):
    """mu_macro vs sigma_n at mu_p=0.5 (stress sensitivity)."""
    sig, mu = [], []
    for tag, d in recs.items():
        if d["case"]["mu_p"] == 0.5:
            sig.append(d["case"]["sigma_target_pa"])
            mu.append(d["level"]["mu_macro"])
    order = np.argsort(sig)
    sig = [sig[i] for i in order]
    mu = [mu[i] for i in order]
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=90)
    ax.plot(sig, mu, "o-", color="tab:purple", lw=2, ms=8,
            label="clump, $\\mu_p=0.5$")
    ax.axhline(0.5, color="green", ls="--", lw=1.2,
               label="$\\mu_p = 0.5$ (target)")
    ax.set_xlabel("normal stress  $\\sigma_n$  [Pa]")
    ax.set_ylabel("measured  $\\mu_{macro}$  [-]")
    ax.set_title("Stress sensitivity at $\\mu_p=0.5$")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig4_shear_band(recs, path):
    """Final bed state of the headline point, clumps coloured by |v|."""
    d = recs.get("mu0.5_sigma4000")
    if d is None or "bed_final" not in d:
        return
    pos = np.asarray(d["bed_final"]["pos"])
    vel = np.asarray(d["bed_final"]["vel"])
    quat = np.asarray(d["bed_final"]["quat"])
    speed = np.linalg.norm(vel, axis=1)

    fig, ax = plt.subplots(figsize=(7.2, 5.2), dpi=90)
    # draw each clump as a line between its two member spheres, coloured by speed
    R, OFF = 0.005, 0.006
    segs = []
    cols = []
    for i in range(len(pos)):
        w, x, y, z = quat[i]
        # rotate the local x-axis (dumbbell axis) into world frame, project to
        # the x-z shear plane
        ex = np.array([1 - 2 * (y * y + z * z), 2 * (x * y - w * z),
                       2 * (x * z - w * y)])
        a = np.array([pos[i, 0] - ex[0] * OFF, pos[i, 2] - ex[2] * OFF])
        b = np.array([pos[i, 0] + ex[0] * OFF, pos[i, 2] + ex[2] * OFF])
        segs.append([a, b])
        cols.append(speed[i])
    norm = plt.Normalize(vmin=speed.min(), vmax=max(speed.max(), 1e-9))
    cmap = plt.get_cmap("viridis")
    lc = LineCollection(segs, colors=cmap(norm(np.array(cols))), lw=3.5,
                        capstyle="round")
    ax.add_collection(lc)
    ax.set_xlim(0, 0.08)
    ax.set_ylim(0, 0.08)
    ax.set_xlabel("x [m] (shear direction)")
    ax.set_ylabel("z [m]")
    ax.set_title("Headline point: final bed (clumps coloured by speed)")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax)
    cb.set_label("|v| [m/s]")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(HERE, "out_full"))
    ap.add_argument("--fig-dir", default=os.path.join(HERE, "figures"))
    args = ap.parse_args()
    os.makedirs(args.fig_dir, exist_ok=True)
    recs, verdict = load_ladder(args.out_dir)
    fig1_calibration(recs, verdict, os.path.join(args.fig_dir, "fig1_calibration.png"))
    fig2_tau_strain(recs, os.path.join(args.fig_dir, "fig2_tau_strain.png"))
    fig3_sigma(recs, os.path.join(args.fig_dir, "fig3_sigma.png"))
    fig4_shear_band(recs, os.path.join(args.fig_dir, "fig4_shear_band.png"))
    print("figures written to", args.fig_dir)


if __name__ == "__main__":
    main()
