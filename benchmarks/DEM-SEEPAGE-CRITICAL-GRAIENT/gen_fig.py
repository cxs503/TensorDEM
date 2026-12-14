#!/usr/bin/env python3
"""Figure generation for DEM-SEEPAGE-CRITICAL-GRAIENT (m32122).

Two panels, all numbers injected from ``results.json`` (zero hand-typed):

  (a) Piping-onset curve: base reaction (base effective stress / submerged
      weight) vs applied hydraulic gradient -- the DEM scan points, the
      linear fit to the statically admissible points, the zero crossing
      (i_c_measured), and the Terzaghi reference i_c = 1.0 (spec soil).
  (b) Effective-stress profile at i = 0: contact-measured (plane-cut /
      Love-Weber) vs the measured-porosity self-weight integral -- the field
      quantity that the piping criterion drives to zero at the threshold.

Output: ``artifacts/DEM-SEEPAGE-CRITICAL-GRAIENT/fig_seepage_critical_gradient.png``
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
ART = REPO / "artifacts" / "DEM-SEEPAGE-CRITICAL-GRAIENT"


def main() -> int:
    res = json.loads((ART / "results.json").read_text())
    main = res["main"]
    c2 = main["C2_critical_gradient"]
    c1 = main["C1_effective_stress"]
    cmp = main["comparison"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))

    # ---- (a) piping-onset curve ------------------------------------------- #
    scan = c2["gradient_scan"]
    g = np.array([r["gradient"] for r in scan])
    b = np.array([r["base_ratio"] for r in scan])
    ok = np.array([r["static_equilibrium"] for r in scan])
    ax1.plot(g[ok], b[ok], "o", ms=7, color="#1f77b4",
             label="DEM static-equilibrium points")
    ax1.plot(g[~ok], b[~ok], "x", ms=9, color="#d62728",
             label="no static equilibrium (heave)")
    # linear fit over the statically admissible points
    g_fit = g[ok & (g > 0.0)]
    b_fit = b[ok & (g > 0.0)]
    if len(g_fit) >= 2:
        slope, intercept = np.polyfit(g_fit, b_fit, 1)
        gs = np.linspace(0.0, float(cmp["i_c_measured"]) * 1.05, 50)
        ax801 = ax1.plot(gs, intercept + slope * gs, "--", color="#2ca02c",
                         label=f"linear fit  b/w = {intercept:.3f} {slope:.3f}·i")
    ax1.axvline(float(cmp["i_c_measured"]), color="#2ca02c", lw=1.5,
                label=f"i_c,DEM = {cmp['i_c_measured']:.3f}")
    ax1.axvline(float(cmp["i_c_ref_spec"]), color="#9467bd", lw=1.5, ls=":",
                label=f"i_c,Terzaghi = {cmp['i_c_ref_spec']:.2f} (spec)")
    ax1.axhline(0.0, color="k", lw=0.6)
    ax1.set_xlabel("applied hydraulic gradient  i  (dimensionless)")
    ax1.set_ylabel("base effective stress / submerged weight")
    ax1.set_title("Piping onset: base reaction vs gradient")
    ax1.legend(fontsize=8, loc="upper right")
    ax1.set_xlim(-0.02, 1.25)
    ax1.set_ylim(-0.05, 1.10)
    ax1.grid(alpha=0.3)

    # ---- (b) effective-stress profile at i = 0 ---------------------------- #
    pts = c1["points"]
    z = np.array([p["z_m"] for p in pts])
    s_meas = np.array([p["sigma_measured_pa"] for p in pts])
    s_ref = np.array([p["sigma_reference_pa"] for p in pts])
    ax2.plot(z, s_meas, "o-", ms=5, color="#1f77b4",
             label="DEM contact-measured (plane-cut)")
    ax2.plot(z, s_ref, "s--", ms=5, color="#ff7f0e",
             label="self-weight integral (measured porosity)")
    ax2.set_xlabel("height above base  z  (m)")
    ax2.set_ylabel("vertical effective stress  $\\sigma'$  (Pa)")
    ax2.set_title("Effective-stress profile at i = 0")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    fig.suptitle(
        f"DEM-SEEPAGE-CRITICAL-GRAIENT  ·  n_particles={main['config']['n_particles']}  "
        f"·  n_meas={cmp['measured_porosity']:.3f}  ·  "
        f"i_c,DEM={cmp['i_c_measured']:.3f} vs Terzaghi {cmp['i_c_ref_spec']:.2f} "
        f"(rel {cmp['rel_error_vs_spec_ref']*100:.1f}%)",
        fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = ART / "fig_seepage_critical_gradient.png"
    fig.savefig(out, dpi=150)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
