#!/usr/bin/env python3
"""Build the figures + markdown report body for
DEM-SHEAR-CAMPBELL-R1-EXPONENT-SWEEP from results.json (no hand-copied numbers).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def load_results(path):
    with open(path) as f:
        return json.load(f)


def fig_sweep(res, out_png):
    pts = sorted(res["points"], key=lambda p: p["gdot"])
    g = np.array([p["gdot"] for p in pts])
    tau = np.array([p["tau_2d_N_per_m"] for p in pts])
    ts = np.array([p["tau_star"] for p in pts])
    sem = np.array([p.get("tau_seed_sem_N_per_m") or 0.0 for p in pts])
    n_high = res["analysis"]["n_bagnold_at_highest_gdot"]
    interval = res["analysis"]["highest_gdot_interval"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ax = axes[0]
    ax.errorbar(g, tau, yerr=sem, fmt="o", color="tab:blue", ms=7,
                capsize=4, label="DEM measured $\\tau$ (2-D N/m)")
    ax.set_xscale("log"); ax.set_yscale("log")
    # reference slope 2 through the highest-gdot point
    gref = np.array([g.min() * 0.8, g.max() * 1.2])
    ax.plot(gref, tau[-1] * (gref / g[-1]) ** 2, "--", color="tab:red",
            label="Bagnold $n=2$ reference")
    if n_high is not None and len(interval) == 2:
        gfit = np.array([interval[0], interval[1]])
        tfit = tau[-2:]
        ax.plot(gfit, tfit, "-", color="tab:green", lw=2,
                label=f"local fit $n={n_high:.3f}$")
    for gi, ti in zip(g, tau):
        ax.annotate(f"{ti:.3g}", (gi, ti), textcoords="offset points",
                    xytext=(4, 6), fontsize=8)
    ax.set_xlabel("shear rate $\\dot\\gamma$ (1/s)")
    ax.set_ylabel("shear stress $\\tau$ (N/m)")
    ax.set_title("Bagnold exponent sweep")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.errorbar(g, ts, yerr=sem / (5.0 * (2e-3) ** 2 * g ** 2), fmt="s",
                color="tab:purple", ms=7, capsize=4)
    ax.axhline(ts[-1], ls=":", color="gray", alpha=0.7)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("shear rate $\\dot\\gamma$ (1/s)")
    ax.set_ylabel(r"$\tau^* = \tau/(\sigma d^2 \dot\gamma^2)$")
    ax.set_title(r"Dimensionless stress plateau (inertial branch)")
    ax.grid(True, which="both", alpha=0.3)
    for gi, ti in zip(g, ts):
        ax.annotate(f"{ti:.3g}", (gi, ti), textcoords="offset points",
                    xytext=(4, 6), fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    return out_png


def fig_traces(trace_files, out_png):
    fig, axes = plt.subplots(1, len(trace_files), figsize=(11, 4.0),
                             squeeze=False)
    for ax, (label, path) in zip(axes[0], trace_files):
        with open(path) as f:
            d = json.load(f)
        strain = np.array(d["strain"])
        tau = np.array(d["tau"])
        ax.plot(strain, tau, lw=0.8, color="tab:blue")
        ax.set_xlabel("strain $\\gamma = \\dot\\gamma t$")
        ax.set_ylabel(r"instantaneous $\tau$ (N/m)")
        ax.set_title(label)
        ax.grid(True, alpha=0.3)
        # mark production averaging window if recorded
        ax.axvspan(d.get("strain_average_from", 0.0), d.get("strain_total", strain[-1]),
                   color="tab:green", alpha=0.12, label="averaging window")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    return out_png


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    res_path = Path(argv[0]) if argv else REPO / "benchmarks" / "artifacts" / "DEM-SHEAR-CAMPBELL-R1-EXPONENT-SWEEP" / "results.json"
    res = load_results(res_path)
    figdir = HERE / "figures"
    figdir.mkdir(exist_ok=True)
    f1 = fig_sweep(res, figdir / "bagnold_exponent_sweep.png")
    trace_files = []
    for gd in (100.0, 1000.0):
        p = figdir / f"trace_g{int(gd)}.json"
        if p.exists():
            trace_files.append((f"gdot={gd:.0f} 1/s", str(p)))
    f2 = None
    if trace_files:
        f2 = fig_traces(trace_files, figdir / "stress_traces.png")
    print(json.dumps({"figures": [str(f1)] + ([str(f2)] if f2 else [])}, indent=1))


if __name__ == "__main__":
    main()
