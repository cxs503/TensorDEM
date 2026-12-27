#!/usr/bin/env python3
"""Figures for DEM-CLUMP-REPOSE-FRICTION-SWEEP (m35561 R1).

Reads ``results.json`` / ``verdict.json`` (zero hand-copied numbers) and writes

* ``fig1_angle_vs_mu_p.png``  -- measured clump repose angle vs particle sliding
  friction, with the Ai et al. 2011 clump band (25-35 deg), the rel_tol=0.2
  reachability window [24, 36] deg, the Luding 2008 sphere baseline and the
  measured equal-volume sphere point;
* ``fig2_quiescence_diag.png`` -- tail mean body speed vs mu_p against the
  quiescence gate (0.01 m/s), and the quiescence step count / heap diagnostics.

Run::

    python benchmarks/DEM-CLUMP-REPOSE-FRICTION-SWEEP/make_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BENCH = Path(__file__).resolve().parent
OUT = BENCH / "figures"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    res = json.loads((BENCH / "results.json").read_text())
    ver = json.loads((BENCH / "verdict.json").read_text())
    runs = res["runs"]["clump"]
    keys = sorted(runs, key=lambda k: runs[k]["mu_p"])
    mu = np.array([runs[k]["mu_p"] for k in keys])
    ang = np.array([np.nan if runs[k]["angle_deg"] is None else runs[k]["angle_deg"]
                    for k in keys])
    hull = np.array([np.nan if runs[k]["measurement"]["angle_hull_deg"] is None
                     or not np.isfinite(runs[k]["measurement"]["angle_hull_deg"])
                     else runs[k]["measurement"]["angle_hull_deg"] for k in keys])
    vms = np.array([runs[k]["tail_mean_speed_m_s"] for k in keys])
    quiesced = [runs[k]["quiesced"] for k in keys]
    steps = np.array([runs[k]["steps"] for k in keys])

    lo, hi = ver["got"]["window_deg"]
    ref_clump = ver["ref"]["repose_angle_clump_band_mid"]
    ref_sph = ver["ref"]["repose_angle_sphere_baseline"]

    # ---- fig 1: angle vs mu_p -------------------------------------------- #
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=140)
    ax.axhspan(25.0, 35.0, color="tab:green", alpha=0.15,
               label="Ai et al. 2011 clump band (25-35 deg)")
    ax.axhline(lo, color="tab:green", ls=":", lw=1.0)
    ax.axhline(hi, color="tab:green", ls=":", lw=1.0)
    ax.axhline(ref_clump, color="tab:green", ls="--", lw=1.0,
               label=f"clump ref {ref_clump:.1f} deg (window [{lo:.0f},{hi:.0f}])")
    ax.axhline(ref_sph, color="0.45", ls="-.", lw=1.0,
               label=f"sphere ref {ref_sph:.1f} deg (Luding 2008)")
    ax.plot(mu, ang, "o-", color="tab:red", label="clump, mu_roll=0 (profile fit)")
    ax.plot(mu, hull, "s--", color="tab:orange", ms=5, lw=1.0,
            label="clump, mu_roll=0 (hull cross-check)")
    sph_key = sorted(res["runs"]["sphere"])
    if sph_key:
        s = res["runs"]["sphere"][sph_key[0]]
        if s["angle_deg"] is not None:
            ax.plot([s["mu_p"]], [s["angle_deg"]], "D", color="tab:blue", ms=8,
                    label=f"sphere baseline, mu_p={s['mu_p']} "
                          f"({s['angle_deg']:.2f} deg)")
    for x, y, q in zip(mu, ang, quiesced):
        ax.annotate(("Q" if q else "nQ"), (x, y), textcoords="offset points",
                    xytext=(4, 6), fontsize=7, color="0.3")
    ax.set_xlabel("particle sliding friction mu_p [-]")
    ax.set_ylabel("angle of repose [deg]")
    ax.set_title("DEM-CLUMP-REPOSE-FRICTION-SWEEP: clump repose angle vs mu_p\n"
                 f"(lifted-box pour, kn=1e6 N/m, mu_roll=0, seed {res['geometry']['seed']})")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="center right")
    ax.set_ylim(0, max(40.0, float(np.nanmax(ang)) * 1.3 + 5))
    fig.tight_layout()
    fig.savefig(OUT / "fig1_angle_vs_mu_p.png")
    plt.close(fig)

    # ---- fig 2: quiescence / heap diagnostics ----------------------------- #
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), dpi=140)
    ax = axes[0]
    ax.plot(mu, vms, "o-", color="tab:purple", label="tail mean body speed")
    ax.axhline(0.01, color="tab:red", ls="--", lw=1.0, label="quiescence gate 0.01 m/s")
    for x, y, q in zip(mu, vms, quiesced):
        ax.annotate("Q" if q else "nQ", (x, y), textcoords="offset points",
                    xytext=(4, 5), fontsize=7, color="0.3")
    ax.set_yscale("log")
    ax.set_xlabel("mu_p [-]")
    ax.set_ylabel("mean body speed at tail end [m/s]")
    ax.set_title("quiescence gate")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)

    ax = axes[1]
    peak = np.array([runs[k]["measurement"]["peak_height"] for k in keys])
    rmax = np.array([runs[k]["measurement"]["max_radius"] for k in keys])
    ax.plot(mu, peak, "o-", color="tab:brown", label="heap peak height [m]")
    ax.plot(mu, rmax, "s--", color="tab:cyan", label="heap max radius [m]")
    ax.set_xlabel("mu_p [-]")
    ax.set_ylabel("heap geometry [m]")
    ax.set_title("settled heap geometry (flat layer => angle ~0)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_quiescence_diag.png")
    plt.close(fig)
    print("wrote", OUT / "fig1_angle_vs_mu_p.png", OUT / "fig2_quiescence_diag.png")


if __name__ == "__main__":
    main()
