#!/usr/bin/env python3
"""Generate the k_int vs porosity comparison figure for DEM-SEEPAGE-KOZENY-CARMAN.

Reads the benchmark results.json (zero hand-copy) and plots:
  * DEM-inferred k_int (LBM pore-scale) vs porosity
  * Kozeny-Carman analytic k_int = phi^3 d^2 / (180 (1-phi)^2)
  * the 20% tolerance band
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from tensordem.seepage import kozeny_carman_intrinsic


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=str,
                        default="artifacts/DEM-SEEPAGE-KOZENY-CARMAN/results.json")
    parser.add_argument("--out", type=str, default="artifacts/DEM-SEEPAGE-KOZENY-CARMAN/kc_figure.png")
    args = parser.parse_args()

    with open(args.results) as f:
        r = json.load(f)

    porosities = [p["porosity"] for p in r["per_porosity"]]
    k_got = [p["k_int_m2"] for p in r["per_porosity"]]
    d = r["params"]["particle_diameter_m"]
    C = r["params"]["kozeny_constant_C"]
    k_ref = [kozeny_carman_intrinsic(phi, d, C) for phi in porosities]

    phi_s = np.linspace(0.34, 0.46, 200)
    k_KC = [kozeny_carman_intrinsic(phi, d, C) for phi in phi_s]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(phi_s, np.array(k_KC) * 1e9, "k--", lw=1.5, label=f"Kozeny-Carman (C={C})")
    ax.fill_between(phi_s, np.array(k_KC) * 0.8e9, np.array(k_KC) * 1.2e9,
                    color="gray", alpha=0.25, label="±20% tolerance")
    ax.plot(porosities, np.array(k_got) * 1e9, "o-", color="C0", lw=2,
            label="DEM-inferred (LBM pore-scale)")
    for phi, kg, kr in zip(porosities, k_got, k_ref):
        rel = abs(kg - kr) / kr
        ax.annotate(f"rel={rel:.2f}", (phi, kg * 1e9),
                    textcoords="offset points", xytext=(6, 8), fontsize=9)
    ax.set_xlabel("Porosity $\\phi$")
    ax.set_ylabel("$k_{int}$ ($\\times 10^{-9}$ m$^2$)")
    ax.set_title("Granular permeability: DEM-inferred vs Kozeny-Carman\n"
                 f"(d={d*1e3:.1f} mm, {r['params']['n_particles']} particles, "
                 f"{r['params']['cells_per_diameter']} cells/d)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"figure -> {args.out}")


if __name__ == "__main__":
    main()
