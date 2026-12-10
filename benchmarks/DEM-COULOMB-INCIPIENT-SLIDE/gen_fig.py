#!/usr/bin/env python
"""Generate the comparison figure for DEM-COULOMB-INCIPIENT-SLIDE.

Reads artifacts/DEM-COULOMB-INCIPIENT-SLIDE/results.json (zero hand-copy:
every number on the plot comes from the JSON) and writes a PNG showing
(a) the downslope displacement vs inclination angle (log scale, rest/slide
split at the 1e-4*R threshold) and (b) the measured transition bracket vs
the Coulomb reference theta_c = arctan(mu).
"""
from __future__ import annotations

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main() -> int:
    res_path = os.path.join(HERE, "..", "..", "artifacts",
                            "DEM-COULOMB-INCIPIENT-SLIDE", "results.json")
    with open(res_path) as fh:
        res = json.load(fh)

    per = res["per_angle"]
    angles = [r["theta_deg"] for r in per]
    disp = [r["slide_disp_m"] for r in per]
    states = [r["state"] for r in per]
    ref = res["ref"]["value_rederived"]
    threshold = res["params"]["slide_threshold_m"]
    got = res["got"]["critical_sliding_angle_deg"]
    rel_err = res["rel_error"]["critical_sliding_angle_deg"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))

    # --- left: displacement vs angle (log scale) ---------------------------
    colors = {"rest": "#1f77b4", "sliding": "#d62728"}
    for a, d, s in zip(angles, disp, states):
        ax1.semilogy(a, max(d, 1e-12), "o", ms=9, color=colors[s],
                      label=f"{s} @ {a:.3f} deg")
    ax1.axhline(threshold, color="k", ls="--", lw=1,
                label=f"slide threshold = 1e-4 R = {threshold:.1e} m")
    ax1.axvline(ref, color="g", ls=":", lw=1.5,
                label=f"ref $\\theta_c$ = arctan($\\mu$) = {ref:.3f} deg")
    ax1.set_xlabel("inclination angle $\\theta$ [deg]")
    ax1.set_ylabel("downslope displacement (last 0.25 s) [m]")
    ax1.set_title("Rest / slide classification")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(fontsize=8, loc="upper left")

    # --- right: measured bracket vs reference -------------------------------
    rest_a = [a for a, s in zip(angles, states) if s == "rest"]
    slide_a = [a for a, s in zip(angles, states) if s == "sliding"]
    ax2.plot([ref, ref], [0, 1], "g:", lw=2,
             label=f"ref {ref:.3f} deg")
    if rest_a:
        ax2.plot([max(rest_a), max(rest_a)], [0.15, 0.85], "b-", lw=3,
                 label=f"largest rest {max(rest_a):.3f} deg")
    if slide_a:
        ax2.plot([min(slide_a), min(slide_a)], [0.15, 0.85], "r-", lw=3,
                 label=f"smallest slide {min(slide_a):.3f} deg")
    if got is not None:
        ax2.plot([got, got], [0.05, 0.95], "k--", lw=1.5,
                 label=f"bracket mid {got:.3f} deg")
    ax2.set_xlim(min(angles) - 2, max(angles) + 2)
    ax2.set_ylim(0, 1)
    ax2.set_yticks([])
    ax2.set_xlabel("angle [deg]")
    ax2.set_title(f"Transition bracket\nrel_err = {rel_err*100:.2f} % "
                  f"(tol {res['tolerance']['rel_tol']*100:.0f} %)")
    ax2.grid(True, axis="x", alpha=0.3)
    ax2.legend(fontsize=8, loc="center right")

    fig.tight_layout()
    out = os.path.join(HERE, "..", "..", "artifacts",
                       "DEM-COULOMB-INCIPIENT-SLIDE", "coulomb_cone.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
