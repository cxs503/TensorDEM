#!/usr/bin/env python3
"""Generate the exp-2 report figures from the comparison artifact.

Reads ``benchmarks/ice-hull-propeller-threefield/comparison.json`` (and the DEM
sweep for the fragment census) and writes two PNGs into
``benchmarks/ice-hull-propeller-threefield/figures/``.  Every number plotted is
read from those artifacts; nothing is typed in by hand.

Figures
-------
* ``fig1_dem_vs_iso_anchor.png`` -- DEM bow reaction (N/m) and mean contact
  pressure (Pa) against the ISO 19906 candidate anchor converted to the case
  calibre, for all three ice thicknesses (log scale).  The anchor is an
  *unverified candidate* (T1 honest FAIL), so the figure is stamped as such.
* ``fig2_fragment_census.png`` -- the DEM fragment-size census (equivalent
  diameter CDF) for the three thicknesses, showing the discretisation
  artefact (a 216-432 particle lattice shatters into singletons).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
COMPARISON = REPO / "benchmarks" / "ice-hull-propeller-threefield" / "comparison.json"
DEM_SWEEP = REPO / "artifacts" / "threefield" / "dem_sweep.json"
FIGDIR = REPO / "benchmarks" / "ice-hull-propeller-threefield" / "figures"


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fig1_dem_vs_iso_anchor(cmp: dict) -> Path:
    cases = cmp["cases"]
    labels = [c["case_id"] for c in cases]
    dem_q = [c["dem"]["resistance_per_width_N_m"] for c in cases]
    iso_q = [c["iso_anchor_converted"]["line_load_n_per_m"] for c in cases]
    dem_p = [c["dem"]["mean_contact_pressure_pa"] for c in cases]
    iso_p = [c["iso_anchor_converted"]["pressure_pa"] for c in cases]
    dev_q = [c["deviation"]["vs_iso_anchor"]["line_load_rel_dev_pct"] for c in cases]
    dev_p = [c["deviation"]["vs_iso_anchor"]["pressure_rel_dev_pct"] for c in cases]

    x = np.arange(len(cases))
    w = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))

    ax = axes[0]
    ax.bar(x - w / 2, dem_q, w, label="DEM bow reaction (N/m)", color="#1f77b4")
    ax.bar(x + w / 2, iso_q, w, label="ISO 19906 candidate (N/m)", color="#d62728",
           alpha=0.85)
    for xi, dq, iq, dv in zip(x, dem_q, iso_q, dev_q):
        ax.annotate(f"{dv:.2f}%\nbelow", (xi, max(dq, iq) * 1.6),
                    ha="center", fontsize=8, color="#333333")
    ax.set_yscale("log")
    ax.set_xticks(x, labels)
    ax.set_ylabel("line load [N/m] (log)")
    ax.set_title("Bow reaction per unit width")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)

    ax = axes[1]
    ax.bar(x - w / 2, dem_p, w, label="DEM mean contact pressure (Pa)",
           color="#1f77b4")
    ax.bar(x + w / 2, iso_p, w, label="ISO 19906 candidate (Pa)", color="#d62728",
           alpha=0.85)
    for xi, dp, ip, dv in zip(x, dem_p, iso_p, dev_p):
        ax.annotate(f"{dv:.2f}%\nbelow", (xi, max(dp, ip) * 1.6),
                    ha="center", fontsize=8, color="#333333")
    ax.set_yscale("log")
    ax.set_xticks(x, labels)
    ax.set_ylabel("pressure [Pa] (log)")
    ax.set_title("Mean contact pressure")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)

    fig.suptitle(
        "DEM hull-ice vs ISO 19906 candidate anchor (exp-2) -- anchor is an "
        "UNVERIFIED CANDIDATE (T1 honest FAIL); comparison NOT admissible for a "
        "verdict",
        fontsize=9, color="#8b0000")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = FIGDIR / "fig1_dem_vs_iso_anchor.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def fig2_fragment_census(dem: dict) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    colors = {"0.3": "#1f77b4", "0.45": "#2ca02c", "0.6": "#d62728"}
    for case in dem["cases"]:
        h = case["case"]["thickness_m"]
        diam = np.array(case["fragments"]["diameters_m"], dtype=float)
        diam = np.sort(diam)
        cdf = np.arange(1, len(diam) + 1) / len(diam)
        key = f"{h:.1f}" if h != 0.45 else "0.45"
        ax.plot(diam, cdf, label=f"h = {h:.2f} m  ({case['fragments']['cluster_count']} clusters)",
                color=colors.get(key, "#7f7f7f"), marker="o", ms=3, lw=1.2)
    ax.set_xscale("log")
    ax.set_xlabel("equivalent fragment diameter [m] (log)")
    ax.set_ylabel("CDF")
    ax.set_title("DEM fragment-size census (unit-width bow section)")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    out = FIGDIR / "fig2_fragment_census.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def main() -> int:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    cmp = _read(COMPARISON)
    dem = _read(DEM_SWEEP)
    out1 = fig1_dem_vs_iso_anchor(cmp)
    out2 = fig2_fragment_census(dem)
    print(json.dumps({"fig1": str(out1.relative_to(REPO)),
                      "fig2": str(out2.relative_to(REPO))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
