#!/usr/bin/env python
"""Generate comparison figures for DEM-SEEPAGE-EFFECTIVE-STRESS (mission 32149, round 2).

Reads the zero-hand-copy results.json and produces:
  * fig_effective_stress.png  -- DEM contact-measured vs analytic linear profile
  * fig_pore_pressure.png     -- DEM hydrostatic vs analytic pore-pressure profile
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

GAMMA_PRIME = 9711.9
GAMMA_W = 9810.0


def main() -> int:
    out_dir = pathlib.Path(__file__).resolve().parent / "artifacts"
    if "--output" in sys.argv:
        out_dir = pathlib.Path(sys.argv[sys.argv.index("--output") + 1])
    results = json.loads((out_dir / "results.json").read_text())
    m = results["measured"]
    H = m["bed_height_m"]

    # ---- effective stress profile ----
    cuts = np.asarray(m["cuts_m"])
    sigma_meas = np.asarray(m["sigma_measured_pa"])
    # Terzaghi self-weight reference from the measured local porosity profile
    # (the column compacts under self-weight, so the spec's constant gamma' is
    # not the correct interior yardstick); the spec-gamma' line is shown for
    # reference.
    sigma_ref = np.asarray(m["sigma_reference_pa"])
    sigma_spec = GAMMA_PRIME * (H - cuts)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(cuts * 1000, sigma_meas, "o-", color="#d62728", lw=1.6,
            label="DEM contact-measured (Love--Weber)")
    ax.plot(cuts * 1000, sigma_ref, "--", color="#1f77b4", lw=1.6,
            label="Terzaghi self-weight, measured $n(z)$")
    ax.plot(cuts * 1000, sigma_spec, ":", color="#9467bd", lw=1.4,
            label=f"spec $\\gamma'={GAMMA_PRIME:.0f}$ N/m$^3$ (phi=0.4)")
    ax.axvspan(0.15 * H * 1000, 0.85 * H * 1000, color="gray", alpha=0.15,
               label="audit window")
    ax.set_xlabel("height above base  z  [mm]")
    ax.set_ylabel("effective vertical stress  $\\sigma'$  [Pa]")
    ax.set_title("DEM-SEEPAGE-EFFECTIVE-STRESS: effective-stress profile")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_effective_stress.png", dpi=150)
    plt.close(fig)

    # ---- pore pressure profile ----
    z_pp = np.asarray(m["pore_pressure_z_m"])
    u_meas = np.asarray(m["pore_pressure_pa"])
    u_analytic = GAMMA_W * (H - z_pp)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(z_pp * 1000, u_meas, "o-", color="#2ca02c", lw=1.6,
            label="DEM hydrostatic (Ergun, $i=0$)")
    ax.plot(z_pp * 1000, u_analytic, "--", color="#1f77b4", lw=1.6,
            label=f"Analytic $u = \\gamma_w (H-z)$, $\\gamma_w={GAMMA_W:.0f}$ N/m$^3$")
    ax.set_xlabel("height above base  z  [mm]")
    ax.set_ylabel("pore water pressure  u  [Pa]")
    ax.set_title("DEM-SEEPAGE-EFFECTIVE-STRESS: pore-pressure profile")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_pore_pressure.png", dpi=150)
    plt.close(fig)

    print(f"figures -> {out_dir}/fig_effective_stress.png, {out_dir}/fig_pore_pressure.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
