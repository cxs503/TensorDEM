#!/usr/bin/env python3
"""Figure for BENCH-DEM-SHEAR-CAMPBELL-R2 (m30208).

Reads ``artifacts/DEM-SHEAR-CAMPBELL-R2/results.json`` (zero hand-copy) and
emits ``artifacts/DEM-SHEAR-CAMPBELL-R2/fig_kinetic_share.png``:

  (a) kinetic (collision-borne) stress share vs area fraction phi on the
      design-task ladder at kappa = 5787 -- the order parameter never crosses
      the 0.5 threshold;
  (b) kinetic stress share vs kappa at phi = 0.80 (committed R3/R4 grids) --
      the share rises to a plateau ~0.08 and never reaches 0.5, even deep in
      the kappa << 1e4 'inertial' band;
  (c) shear stress tau vs phi (log scale) -- the concentration route.

The 0.5 crossing line and the reference kappa_c = 1e4 band are drawn as
pre-declared guides, not as fitted curves.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
ART = REPO / "artifacts" / "DEM-SHEAR-CAMPBELL-R2"
RES = ART / "results.json"

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception as e:  # pragma: no cover
    print(f"matplotlib unavailable: {e}")
    raise SystemExit(0)


def main() -> int:
    r = json.loads(RES.read_text())
    ladder = r["ladder"]
    kaxis = r["kappa_axis_crosscheck"]["points"]

    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.4))

    # (a) kinetic share vs phi (ladder)
    a = ax[0]
    phis = [p["phi"] for p in ladder]
    shares = [p["kinetic_stress_share"] for p in ladder]
    a.plot(phis, shares, "o-", color="#1565c0", ms=6, lw=1.4,
           label=r"$\kappa=5787$ ($k_n=10^4,\ \dot\gamma=1$)")
    a.axhline(0.5, ls="--", color="#c62828", lw=1.2,
              label="kinetic share = 0.5 (crossing)")
    a.set_xlabel(r"area fraction $\phi$")
    a.set_ylabel("kinetic stress share")
    a.set_title("(a) order parameter on the phi ladder")
    a.invert_xaxis()
    a.set_ylim(0, 0.55)
    a.grid(True, alpha=0.3)
    a.legend(fontsize=7)

    # (b) kinetic share vs kappa (kappa axis, phi=0.80)
    b = ax[1]
    ks = [p["kappa"] for p in kaxis]
    sh = [p["kinetic_stress_share"] for p in kaxis]
    b.semilogx(ks, sh, "s-", color="#2e7d32", ms=4, lw=1.2,
               label=r"$\phi=0.80$ (R3/R4 grids)")
    b.axhline(0.5, ls="--", color="#c62828", lw=1.2,
              label="kinetic share = 0.5 (crossing)")
    b.axvspan(1.0e4 / 3.0, 1.0e4 * 3.0, color="0.85", alpha=0.5,
              label=r"Campbell $\kappa_c\sim10^4$ (factor-3 band)")
    b.set_xlabel(r"$\kappa = k_n/(\rho d^3 \dot\gamma^2)$")
    b.set_ylabel("kinetic stress share")
    b.set_title("(b) order parameter on the kappa axis")
    b.set_ylim(0, 0.55)
    b.grid(True, which="both", alpha=0.3)
    b.legend(fontsize=7)

    # (c) shear stress vs phi (log)
    c = ax[2]
    c.semilogy(phis, [p["tau"] for p in ladder], "o-", color="#6a1b9a", ms=6, lw=1.4)
    c.set_xlabel(r"area fraction $\phi$")
    c.set_ylabel(r"$\tau$ (DEM units)")
    c.set_title("(c) stress on the concentration route")
    c.invert_xaxis()
    c.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    out = ART / "fig_kinetic_share.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
