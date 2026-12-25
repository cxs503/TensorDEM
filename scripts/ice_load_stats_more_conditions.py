#!/usr/bin/env python3
"""Multi-condition ice-load extreme-value benchmark (material-gap ticket).

Extends report #842 (single condition) to a grid of ice thickness x speed.
Writes ``artifacts/ice_load_stats_more_conditions/{results.json,verdict.json}``
and the report figures.  Every reported number is read back from the JSON.

Usage:  python scripts/ice_load_stats_more_conditions.py
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from tensordem.ice_load_extremes import (  # noqa: E402
    IceCondition, gpd_cdf, run_grid,
)

OUT = ROOT / "artifacts" / "ice_load_stats_more_conditions"

#: design envelope: ice thickness [m] x speed [m/s]
H_GRID = (0.5, 1.0, 1.5, 2.0)
V_GRID = (2.0, 4.0, 6.0)
SEED_BASE = 20260


def build_conditions() -> list[IceCondition]:
    conds = []
    for i, h in enumerate(H_GRID):
        for j, v in enumerate(V_GRID):
            conds.append(IceCondition(
                h=h, v=v, seed=SEED_BASE + 10 * i + j,
                label=f"h{h:g}m_v{v:g}ms"))
    return conds


def make_figures(grid: dict) -> list[tuple[str, str]]:
    """Return [(filename, caption)] of the report figures."""
    rows = grid["rows"]
    figs: list[tuple[str, str]] = []

    # Figure 1: R100 fit vs true across the grid (log scale)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for v in V_GRID:
        sel = [r for r in rows if r["condition"]["v"] == v]
        hs = [r["condition"]["h"] for r in sel]
        rt = [r["r100"]["true"] / 1e6 for r in sel]
        rf = [r["r100"]["fit"] / 1e6 for r in sel]
        ax.plot(hs, rt, "o--", label=f"V={v:g} m/s true")
        ax.plot(hs, rf, "s-", label=f"V={v:g} m/s fitted")
    ax.set_xlabel("ice thickness h [m]")
    ax.set_ylabel("R100 [MPa]")
    ax.set_yscale("log")
    ax.set_title("R100 return level: fitted GPD vs analytic truth")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    figs.append(("fig_r100_grid.png",
                 "Figure 1. R100 return level across the thickness x speed grid: "
                 "fitted GPD (solid) vs the analytic truth (dashed)."))
    fig.savefig(OUT / "fig_r100_grid.png", dpi=100)
    plt.close(fig)

    # Figure 2: GPD CDF of one representative condition (fit vs truth)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0))
    for ax, key in zip(axes, ("h0.5m_v2ms", "h2m_v6ms")):
        r = next(x for x in rows if x["condition"]["key"] == key)
        truth = r["truth"]
        grid_x = np.linspace(0.0, 6.0 * truth["sigma_t"], 300)
        ax.plot(grid_x / 1e6, gpd_cdf(grid_x, truth["sigma_t"], truth["xi_t"]),
                label="true GPD")
        ax.plot(grid_x / 1e6,
                gpd_cdf(grid_x, r["fit"]["sigma"], r["fit"]["xi"]),
                label="fitted GPD")
        ax.set_xlabel("exceedance [MPa]")
        ax.set_ylabel("CDF")
        ax.set_title(f"{key}\n$\\sigma$={r['fit']['sigma']/1e6:.3f}, "
                     f"$\\xi$={r['fit']['xi']:.3f}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle("GPD exceedance CDF: fit vs truth (two corner conditions)")
    fig.tight_layout()
    figs.append(("fig_gpd_cdf.png",
                 "Figure 2. GPD exceedance CDF of the two corner conditions "
                 "(thin ice / low speed and thick ice / high speed): fitted "
                 "curve vs the analytic truth."))
    fig.savefig(OUT / "fig_gpd_cdf.png", dpi=100)
    plt.close(fig)

    # Figure 3: design pressure vs ISO 19906 at 5 m^2
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for v in V_GRID:
        sel = [r for r in rows if r["condition"]["v"] == v]
        hs = [r["condition"]["h"] for r in sel]
        pd_ = [r["checks"]["design"]["detail"]["p_design"] / 1e6 for r in sel]
        pi_ = [r["checks"]["design"]["detail"]["p_iso"] / 1e6 for r in sel]
        ax.plot(hs, pi_, "o--", label=f"V={v:g} m/s ISO 19906")
        ax.plot(hs, pd_, "s-", label=f"V={v:g} m/s design (R100 x area law)")
    ax.set_xlabel("ice thickness h [m]")
    ax.set_ylabel("pressure at 5 m$^2$ [MPa]")
    ax.set_title("Design pressure vs ISO 19906 at the 5 m$^2$ patch")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    figs.append(("fig_design_vs_iso.png",
                 "Figure 3. 5 m$^2$ design pressure from the extreme chain "
                 "(R100 x fitted area law) vs the ISO 19906 pressure-area law "
                 "across the grid."))
    fig.savefig(OUT / "fig_design_vs_iso.png", dpi=100)
    plt.close(fig)

    # Figure 4: check-suite heatmap (12 conditions x 6 checks, normalised)
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    names = ["param", "gpd", "ks", "r100", "n_ci", "design"]
    bands = [0.05, 0.10, 0.05, 0.10, 0.10, 0.15]
    M = np.zeros((len(rows), len(names)))
    for i, r in enumerate(rows):
        for j, nm in enumerate(names):
            val = r["checks"][nm]["value"]
            # normalised distance to the band edge (ks: inverted)
            if nm == "ks":
                M[i, j] = (bands[j] - val) / bands[j]
            else:
                M[i, j] = (val - bands[j]) / bands[j]
    im = ax.imshow(np.clip(M, -1.5, 1.5), cmap="RdYlGn", vmin=-1.5, vmax=1.5,
                   aspect="auto")
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(rows)),
                  [r["condition"]["key"] for r in rows], fontsize=7)
    ax.set_title("Check suite across the grid (green = inside band)")
    fig.colorbar(im, ax=ax, label="normalised margin (green good)")
    fig.tight_layout()
    figs.append(("fig_check_heatmap.png",
                 "Figure 4. Normalised margin of every check for every "
                 "condition (green = inside the report-#842 band)."))
    fig.savefig(OUT / "fig_check_heatmap.png", dpi=100)
    plt.close(fig)
    return figs


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    conds = build_conditions()
    grid = run_grid(conds)
    grid["runtime_s"] = round(time.time() - t0, 2)
    grid["n_conditions"] = len(conds)

    (OUT / "results.json").write_text(json.dumps(grid, indent=1))

    # verdict: one box per (condition, check)
    boxes = []
    for r in grid["rows"]:
        for nm, c in r["checks"].items():
            boxes.append({
                "condition": r["condition"]["key"], "check": nm,
                "value": c["value"], "band": c["band"], "pass": c["pass"],
            })
    verdict = {
        "mission_id": 35093,
        "ticket": "ice-load-statistics",
        "n_conditions": grid["n_conditions"],
        "n_boxes": len(boxes),
        "n_violations": grid["n_violations"],
        "all_pass": grid["all_pass"],
        "verdict": "PASS" if grid["all_pass"] else "HONEST-FAIL",
        "boxes": boxes,
    }
    (OUT / "verdict.json").write_text(json.dumps(verdict, indent=1))

    figs = make_figures(grid)
    (OUT / "figures.json").write_text(json.dumps(
        [{"name": n, "caption": c} for n, c in figs], indent=1))

    print(json.dumps({
        "n_conditions": grid["n_conditions"],
        "n_boxes": grid["n_boxes"],
        "n_violations": grid["n_violations"],
        "all_pass": grid["all_pass"],
        "runtime_s": grid["runtime_s"],
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
