#!/usr/bin/env python3
"""Figures for DEM-CLUMP-REPOSE-CONICAL (R2).

Fig 1: settled pile cross-section (x-z scatter of body COMs) with the radial
       upper envelope and the spec upper-2/3 flank fit (dumbbell, reduced-count
       visualisation run, n=108, same protocol/params as the full run).
Fig 2: measured repose angles vs the literature references (clump band 25-35
       deg, Ai et al. 2011; sphere 22 deg, Luding 2008) with the 20% tolerance
       band on the clump quantity.

All numbers are read from results.json (no hand-typed values).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tensordem.particle.clump_dem import measure_repose_angle  # noqa: E402


def flank_upper23(pos, n_bins=28, crest_frac=0.05, reject=2.0):
    pos = np.asarray(pos, float)
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    z = z - z.min()
    r = np.hypot(x, y)
    r_max, z_peak = r.max(), z.max()
    edges = np.linspace(0, r_max, n_bins + 1)
    centres, tops = [], []
    for k in range(n_bins):
        m = (r >= edges[k]) & (r < edges[k + 1])
        if m.any():
            centres.append(0.5 * (edges[k] + edges[k + 1]))
            tops.append(float(z[m].max()))
    centres, tops = np.array(centres), np.array(tops)
    sel = (tops >= z_peak / 3.0) & (centres >= crest_frac * r_max)
    cx, cz = centres[sel], tops[sel]
    for _ in range(2):
        coef = np.polyfit(cx, cz, 1)
        resid = cz - np.polyval(coef, cx)
        sd = resid.std()
        if sd <= 0:
            break
        keep = np.abs(resid) <= reject * sd
        if keep.sum() < 4 or keep.all():
            break
        cx, cz = cx[keep], cz[keep]
    coef = np.polyfit(cx, cz, 1)
    return coef, cx, cz, centres, tops


def main():
    full = json.load(open(ROOT / "artifacts/DEM-CLUMP-REPOSE-CONICAL/results.json"))
    rows = {r["shape"]: r for r in full["rows"]}
    cl, sp = rows["dumbbell"], rows["sphere"]
    out = HERE / "figures"
    out.mkdir(exist_ok=True)

    # ---- Fig 1: pile cross-section (reduced-count visualisation run) ---- #
    vis = json.load(open("/tmp/conical_fig/results.json"))["rows"][0]
    pos = np.array(vis["positions"])
    coef, cx, cz, centres, tops = flank_upper23(pos)
    angle = math.degrees(math.atan(-coef[0]))
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=140)
    ax.scatter(pos[:, 0] * 1e3, (pos[:, 2] - pos[:, 2].min()) * 1e3,
               s=6, c="steelblue", alpha=0.55, label="body COMs (x-z)")
    ax.plot(centres * 1e3, tops * 1e3, "k-", lw=1.2, label="upper envelope")
    rr = np.linspace(cx.min(), cx.max(), 50)
    ax.plot(rr * 1e3, np.polyval(coef, rr) * 1e3, "r--", lw=1.6,
            label=f"upper-2/3 flank fit = {angle:.1f} deg")
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("z above floor [mm]")
    ax.set_title("Settled dumbbell pile (n=108 visualisation run, same protocol)\n"
                 f"full run n={cl['n_particles']}: {cl['angle_deg']:.1f} deg")
    ax.legend(fontsize=8)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(out / "fig1_pile_cross_section.png")
    plt.close(fig)

    # ---- Fig 2: measured angles vs references --------------------------- #
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=140)
    # clump band 25-35 deg (Ai et al. 2011)
    ax.axhspan(25, 35, color="orange", alpha=0.25,
               label="Ai et al. 2011 clump band 25-35 deg")
    ax.axhline(30, color="darkorange", lw=1.0, ls=":")
    # tolerance band on the clump ref (30 deg +/- 20%)
    ax.axhspan(24, 36, color="green", alpha=0.12,
               label="20% tolerance band on 30 deg ref [24, 36]")
    ax.axhline(22, color="gray", lw=1.0, ls=":",
               label="Luding 2008 sphere baseline 22 deg")
    ax.bar(["clump\n(dumbbell)", "sphere\nbaseline"],
           [cl["angle_deg"], sp["angle_deg"]],
           color=["steelblue", "lightsteelblue"], width=0.5,
           edgecolor="k", lw=0.6)
    for i, (v, ref) in enumerate([(cl["angle_deg"], 30.0),
                                  (sp["angle_deg"], 22.0)]):
        ax.annotate(f"{v:.1f} deg\n(ref {ref:.0f}, err "
                    f"{abs(v - ref) / ref * 100:.0f}%)",
                    (i, v), textcoords="offset points", xytext=(0, 6),
                    ha="center", fontsize=9)
    ax.set_ylabel("repose angle [deg]")
    ax.set_ylim(0, 42)
    ax.set_title("DEM-CLUMP-REPOSE-CONICAL R2: measured vs literature")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "fig2_angle_vs_reference.png")
    plt.close(fig)
    print("figures written to", out)


if __name__ == "__main__":
    main()
