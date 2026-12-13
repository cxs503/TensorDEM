#!/usr/bin/env python3
"""Analyse results.json for BENCH-DEM-SHEAR-CAMPBELL-R1-BAGNOLD.

Reads results.json (written by run.py), writes analysis.json (all headline
numbers, zero hand-copy) and three figures:
  fig1_tau_star_vs_kappa.png  tau* vs kappa with n=2 (Bagnold) and n=0 (elastic) guides
  fig2_exponent_vs_kappa.png  local Bagnold exponent n vs kappa (does it reach 2?)
  fig3_overlap_wall.png       mean overlap ratio vs kappa (the validity wall)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RES = HERE / "results.json"
CASE = HERE / "case.json"


def main():
    res = json.loads(RES.read_text())
    case = json.loads(CASE.read_text())
    pts = res["points"]
    gated = [q for q in pts if q["gates"]["all"]]

    kap = np.array([q["kappa"] for q in pts])
    tst = np.array([q["tau_star"] for q in pts])
    gdot = np.array([q["gamma_dot"] for q in pts])
    tau = np.array([q["tau"] for q in pts])
    ov = np.array([q["mean_overlap_ratio"] for q in pts])

    # global fits
    def slope(x, y):
        b, _ = np.polyfit(np.log(x), np.log(y), 1)
        return float(b)

    n_gated = res["n_gated"]
    n_all = res["n_all_points"]
    # beta = d ln tau* / d ln kappa over gated points (tau* = tau/(rho d^2 gdot^2))
    gk = [q for q in gated]
    beta_gated = (slope([q["kappa"] for q in gk], [q["tau_star"] for q in gk])
                 if len(gk) >= 2 else None)

    analysis = {
        "case": res["case"], "mission_id": res["mission_id"], "round": res["round"],
        "ref_n": res["ref_n"], "rel_tol": res["rel_tol"],
        "n_gated": n_gated, "n_all_points": n_all,
        "beta_gated": beta_gated,
        "n_gated_from_beta": None if beta_gated is None else 2.0 * (1.0 - beta_gated),
        "rel_error_n_gated": res["rel_error_n_gated"],
        "n_gated_points": res["n_gated_points"],
        "kappa_gated_min": res["kappa_gated_min"],
        "kappa_gated_max": res["kappa_gated_max"],
        "reaches_inertial_kappa_le_1": res["reaches_inertial_kappa_le_1"],
        "verdict": res["verdict"],
        "local_exponents": res["local_exponents"],
        "points": pts,
    }
    (HERE / "analysis.json").write_text(json.dumps(analysis, indent=1))

    # ---- fig 1: tau* vs kappa ----
    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=140)
    order = np.argsort(kap)
    ax.loglog(kap[order], tst[order], "o-", ms=5, lw=1,
              label="measured (all points)")
    gk_k = np.array([q["kappa"] for q in gated])
    gk_t = np.array([q["tau_star"] for q in gated])
    oo = np.argsort(gk_k)
    ax.loglog(gk_k[oo], gk_t[oo], "s", ms=7, mfc="none", mec="k",
              label="gated (validity OK)")
    # guides: tau* ~ kappa^beta ; n=2 -> beta=0 (flat), n=0 -> beta=1
    kk = np.logspace(math.log10(kap.min() * 0.5), math.log10(kap.max() * 2), 50)
    ax.loglog(kk, tst.max() * (kk / kap.max()) ** 0.0, "--", color="tab:green",
              lw=1, label="Bagnold n=2 (beta=0, flat)")
    ax.loglog(kk, tst.max() * (kk / kap.max()) ** 1.0, "--", color="tab:red",
              lw=1, label="elastic n=0 (beta=1)")
    ax.set_xlabel(r"$\kappa = k_n/(\rho d^3 \dot\gamma^2)$")
    ax.set_ylabel(r"$\tau^* = \tau/(\rho d^2 \dot\gamma^2)$")
    ax.set_title("Campbell elastic limit: $\\tau^*(\\kappa)$, N=%d, $\\phi$=0.80"
                 % res["n_particles"])
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "fig1_tau_star_vs_kappa.png")
    plt.close(fig)

    # ---- fig 2: local exponent vs kappa ----
    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=140)
    loc = res["local_exponents"]
    xm = [math.sqrt(q["kappa_lo"] * q["kappa_hi"]) for q in loc]
    ym = [q["n_local"] for q in loc]
    ax.semilogx(xm, ym, "o-", ms=6, lw=1, color="tab:blue",
                label="local $n=d\\ln\\tau/d\\ln\\dot\\gamma$")
    ax.axhline(2.0, color="tab:green", ls="--", lw=1, label="Bagnold n=2")
    ax.axhline(0.0, color="tab:red", ls="--", lw=1, label="elastic n=0")
    ax.axvline(1.0, color="gray", ls=":", lw=1)
    ax.text(1.0, ax.get_ylim()[1] * 0.9, " $\\kappa$=1", rotation=90,
            fontsize=8, va="top")
    ax.set_xlabel(r"$\kappa$ (geometric mean of pair)")
    ax.set_ylabel("local Bagnold exponent $n$")
    ax.set_title("Bagnold exponent vs $\\kappa$ (does $n\\to2$ as $\\kappa\\to0$?)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "fig2_exponent_vs_kappa.png")
    plt.close(fig)

    # ---- fig 3: overlap wall ----
    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=140)
    oo = np.argsort(kap)
    ax.semilogx(kap[oo], ov[oo], "o-", ms=6, lw=1, color="tab:purple",
                label="mean overlap / d")
    ax.axhline(0.12, color="tab:red", ls="--", lw=1,
               label="validity gate 0.12")
    if res["kappa_gated_min"]:
        ax.axvline(res["kappa_gated_min"], color="tab:green", ls=":", lw=1)
        ax.text(res["kappa_gated_min"], ax.get_ylim()[1] * 0.9,
                " lowest gated $\\kappa$", rotation=90, fontsize=8, va="top")
    ax.set_xlabel(r"$\kappa$")
    ax.set_ylabel("mean overlap / d")
    ax.set_title("Linear-spring validity wall (overlap gate)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "fig3_overlap_wall.png")
    plt.close(fig)

    print("analysis.json + 3 figures written")
    print("n_gated=", n_gated, "n_all=", n_all, "beta_gated=", beta_gated,
          "verdict=", res["verdict"])


if __name__ == "__main__":
    main()
