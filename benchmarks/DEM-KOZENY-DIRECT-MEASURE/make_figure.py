#!/usr/bin/env python3
"""Generate figures for the DEM-KOZENY-DIRECT-MEASURE report.

Reads results.json and produces:
* fig1_kozeny_vs_porosity.png: C(φ) measured vs classical C=180, with the
  15% tolerance band.
* fig2_k_int_vs_kc.png: k_int(φ) measured vs K-C prediction (C=180).
* fig3_velocity_slice.png: velocity field slice from the phi=0.40 run
  (if history/field data available; otherwise a porosity slice).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    results_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("artifacts/DEM-KOZENY-DIRECT-MEASURE/results.json")
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else results_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    data = json.loads(results_path.read_text())
    per = data["per_porosity"]
    phis = [r["porosity"] for r in per]
    Cs = [r["C_measured"] for r in per]
    ks = [r["k_int_m2"] for r in per]
    C_classical = data["params"]["kozeny_constant_C_classical"]
    d = data["params"]["particle_diameter_m"]

    # K-C prediction
    ks_kc = [phi**3 * d**2 / (C_classical * (1 - phi) ** 2) for phi in phis]

    # ---- Fig 1: C(φ) vs classical ----
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axhline(C_classical, color="k", ls="--", lw=1.5, label=f"Classical C = {C_classical:.0f}")
    ax.axhspan(C_classical * 0.85, C_classical * 1.15, color="g", alpha=0.15, label="±15% band")
    ax.plot(phis, Cs, "o-", color="tab:blue", lw=2, ms=8, label="Measured C(φ)")
    for phi, C in zip(phis, Cs):
        ax.annotate(f"{C:.0f}", (phi, C), textcoords="offset points", xytext=(0, 10),
                    ha="center", fontsize=9)
    ax.set_xlabel("Porosity φ")
    ax.set_ylabel("Kozeny constant C")
    ax.set_title("Direct measurement: Kozeny constant vs porosity\n(DEM packing + pore-scale D3Q19 LBM Stokes flow)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_kozeny_vs_porosity.png", dpi=150)
    plt.close(fig)

    # ---- Fig 2: k_int(φ) vs K-C ----
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogy(phis, ks, "o-", color="tab:blue", lw=2, ms=8, label="Measured k_int")
    ax.semilogy(phis, ks_kc, "s--", color="tab:red", lw=2, ms=8, label="K-C prediction (C=180)")
    ax.set_xlabel("Porosity φ")
    ax.set_ylabel("Intrinsic permeability k_int (m²)")
    ax.set_title("Intrinsic permeability vs Kozeny-Carman prediction")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_k_int_vs_kc.png", dpi=150)
    plt.close(fig)

    print(f"Figures written to {out_dir}")
    print(f"  fig1_kozeny_vs_porosity.png")
    print(f"  fig2_k_int_vs_kc.png")


if __name__ == "__main__":
    main()
