#!/usr/bin/env python3
"""Generate report figures for DEM-LATTICE-ELASTICITY-3D benchmark.

Produces two figures from the benchmark results JSON (no hand-copied numbers):

  fig1_cubic_lattice_validation.png  -- C11/C12/C44 across the four independent
      reference routes + the solver measurement, vs the Born & Huang 1954
      closed-form rationals (bar chart with relative-error annotation).
  fig2_relative_error_vs_tolerance.png -- relative error of every reported
      quantity vs the 2% tolerance and the 1e-9 precision gates (log scale).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results.json"


def load() -> dict:
    with open(RESULTS) as f:
        return json.load(f)


def fig1(results: dict) -> Path:
    """Bar chart: four reference routes + measured vs closed-form rationals."""
    quantities = ["C11_Pa", "C12_Pa", "C44_Pa"]
    labels = ["C11", "C12", "C44"]
    ref = [results["reference"][q] for q in quantities]
    routes = results["reference_routes"]["routes"]
    route_values = {r["route"]: [r[q] for q in quantities]
                    for r in results["reference_routes"]["values"]}
    measured = [results["measured"][q] for q in quantities]

    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(quantities))
    width = 0.13

    # Closed-form rationals (R1) as the reference line.
    ax.axhline(ref[0], color="black", ls="--", lw=1.2, alpha=0.6,
               label=f"Born & Huang 1954 closed form (C11 = {ref[0]:.4g} Pa)")
    ax.axhline(ref[1], color="black", ls=":", lw=1.2, alpha=0.6,
               label=f"C12 = C44 = {ref[1]:.4g} Pa")

    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]
    for i, route in enumerate(routes):
        vals = route_values[route]
        ax.bar(x + (i - 2) * width, vals, width, label=route,
               color=colors[i], alpha=0.85)
    ax.bar(x + 2 * width, measured, width, label="Solver measurement (affine_patch)",
           color="#CCB974", alpha=0.95, edgecolor="black")

    # Relative-error annotation on the measured bars.
    for q, m, r in zip(range(3), measured, ref):
        err = abs(m / r - 1.0)
        ax.text(q + 2 * width, m * 1.02, f"err {err:.1e}",
                ha="center", va="bottom", fontsize=9, rotation=0)

    ax.set_ylabel("Elastic constant (Pa)", fontsize=12)
    ax.set_title("DEM-LATTICE-ELASTICITY-3D: Cauchy-Born cubic elastic constants\n"
                 "four independent reference routes + solver measurement vs closed form",
                 fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, ref[0] * 1.25)
    plt.tight_layout()

    out = HERE / "fig1_cubic_lattice_validation.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def fig2(results: dict) -> Path:
    """Relative error of every reported quantity vs the gates (log scale)."""
    rel = results["relative_errors"]
    quantities = list(rel.keys())
    errors = [rel[q] for q in quantities]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(quantities))
    ax.bar(x, errors, color="#4C72B0", alpha=0.85)
    ax.axhline(0.02, color="red", ls="--", lw=1.5,
               label="2% tolerance (Cij gate)")
    ax.axhline(1e-9, color="green", ls="--", lw=1.5,
               label="1e-9 precision gate (nu / Zener / route agreement)")
    ax.set_yscale("log")
    ax.set_ylim(1e-17, 0.1)
    ax.set_xticks(x)
    ax.set_xticklabels(quantities, rotation=20, ha="right")
    ax.set_ylabel("Relative error vs closed form", fontsize=12)
    ax.set_title("DEM-LATTICE-ELASTICITY-3D: all reported quantities vs gates",
                 fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3, which="both")
    plt.tight_layout()

    out = HERE / "fig2_relative_error_vs_tolerance.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> None:
    results = load()
    f1 = fig1(results)
    f2 = fig2(results)
    print(f"fig1: {f1}")
    print(f"fig2: {f2}")


if __name__ == "__main__":
    main()
