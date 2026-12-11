#!/usr/bin/env python3
"""Generate the mu(I) fit figure for DEM-PLANE-SHEAR-MUI-FIT (m31369).

Reads results.json (zero-hand-copy: all numbers injected from the JSON),
plots the measured (I_bulk, mu_bulk) points, the da Cruz linear law
(mu = 0.22 + 1.0*I), and the fitted line, and saves a PNG.
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
BENCH_DIR = Path(__file__).resolve().parent
for _p in (str(REPO / "benchmarks" / "plane_shear_mu_i"),):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from reference_2d import MU_MIN_2D, B_2D, SATURATION_I, mu_2d  # noqa: E402

results_path = Path(sys.argv[1]) if len(sys.argv) > 1 else BENCH_DIR / "results.json"
out_png = Path(sys.argv[2]) if len(sys.argv) > 2 else BENCH_DIR / "fig_mu_i_fit.png"

results = json.loads(results_path.read_text())
points = results["points"]
fit = results["fit"]

I_bulk = np.array([p["I_bulk"] for p in points])
mu_bulk = np.array([p["mu_bulk"] for p in points])
I_fit = np.linspace(0.0, 0.25, 100)
mu_ref = mu_2d(I_fit)
mu_fit_line = (fit["intercept"] + fit["slope"] * I_fit
               if np.isfinite(fit["intercept"]) else np.full_like(I_fit, np.nan))

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(I_fit, mu_ref, "k--", lw=1.5,
        label=f"da Cruz 2005: $\\mu = {MU_MIN_2D:.2f} + {B_2D:.1f}\\,I$")
ax.plot(I_fit, mu_fit_line, "r-", lw=1.5,
        label=(f"fit: $\\mu = {fit['intercept']:.3f} + {fit['slope']:.3f}\\,I$"
               if np.isfinite(fit["intercept"]) else "fit: n<2 (degenerate)"))
ax.scatter(I_bulk, mu_bulk, c="b", s=60, zorder=5,
           label="measured (I_bulk, mu_bulk)")
for p in points:
    ax.annotate(f"I$_t$={p['I_target']:.2f}\n"
                f"p={p['p_bulk']:.0f} Pa",
                (p["I_bulk"], p["mu_bulk"]),
                textcoords="offset points", xytext=(8, -14), fontsize=8)
ax.axvline(SATURATION_I, color="gray", ls=":", lw=1,
           label=f"linear-regime cutoff I={SATURATION_I}")
ax.set_xlabel("inertial number $I_{bulk}$ (measured)")
ax.set_ylabel("bulk friction $\\mu_{bulk}$")
ax.set_title("DEM-PLANE-SHEAR-MUI-FIT: 2-D disk mu(I) vs da Cruz linear law")
ax.legend(loc="upper left", fontsize=9)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(out_png, dpi=150)
print(f"wrote {out_png}")
