#!/usr/bin/env python3
"""Generate the W55 dt/t_c scan figure: convergence vs Johnson analytic baseline.

Three panels:
  1. t_c relative error vs dt/t_c (quantisation bias, 5% threshold band)
  2. restitution deviation vs dt/t_c (2% threshold)
  3. energy error (max trajectory + post-separation) vs dt/t_c, log-log,
     showing the O(dt) first-order monotonic decrease
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
ART = json.load(open(ROOT / "benchmarks/hertz/dt_scan.json"))

scan = ART["scan"]
x = [r["dt_over_tc"] for r in scan]           # N = t_c / dt
tc_err = [r["tc_rel_error"] * 100 for r in scan]
e_dev = [r["restitution_deviation"] * 100 for r in scan]
emax = [r["energy_error_max"] for r in scan]
efinal = [r["energy_error_final"] for r in scan]

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))

# --- Panel 1: t_c error ----------------------------------------------------- #
ax = axes[0]
ax.plot(x, tc_err, "o-", color="#1f77b4", lw=1.6, ms=5,
        label="measured $t_c$ vs Johnson closed form")
ax.axhline(0.0, color="k", lw=0.8)
ax.axhspan(-5.0, 5.0, color="#1f77b4",alpha=0.08,
           label="±5% acceptance band")
ax.axvline(169.0, color="crimson", ls="--", lw=1.2,
           label="stability guard $N=169$")
ax.set_xlabel("$N = t_c / \\Delta t$")
ax.set_ylabel("$t_c$ relative error  [%]")
ax.set_title("(a) Contact duration $t_c$")
ax.legend(fontsize=8, loc="upper right")
ax.set_xlim(150, 1050)
ax.grid(alpha=0.3)

# --- Panel 2: restitution ---------------------------------------------------- #
ax = axes[1]
ax.plot(x, e_dev, "s-", color="#2ca02c", lw=1.6, ms=5,
        label="$|e-1|$, $e=v_{out}/v_{in}$")
ax.axhline(2.0, color="crimson", ls="--", lw=1.2,
           label="2% threshold")
ax.set_xlabel("$N = t_c / \\Delta t$")
ax.set_ylabel("restitution deviation  [%]")
ax.set_title("(b) Restitution coefficient $e$")
ax.legend(fontsize=8, loc="upper right")
ax.set_xlim(150, 1050)
ax.grid(alpha=0.3)

# --- Panel 3: energy error (log-log) ----------------------------------------- #
ax = axes[2]
ax.loglog(x, emax, "o-", color="#ff7f0e", lw=1.6, ms=5,
          label="max $|E(t)-E_0|/E_0$ (trajectory)")
ax.loglog(x, efinal, "^-", color="#9467bd", lw=1.4, ms=5,
          label="$|e^2-1|$ (post-separation)")
# O(dt) reference: emax at N=169 scaled by 169/N
ref = [emax[0] * 169.0 / n for n in x]
ax.loglog(x, ref, "k--", lw=1.0, alpha=0.7, label="$\\propto 1/N$ (first order)")
ax.set_xlabel("$N = t_c / \\Delta t$")
ax.set_ylabel("energy error  [rel.]")
ax.set_title("(c) Energy error, monotonic in $\\Delta t$")
ax.legend(fontsize=8, loc="upper right")
ax.grid(alpha=0.3, which="both")

fig.suptitle(
    "W55  TensorDEM Hertz impact: $\\Delta t/t_c$ scan vs Johnson (1985) analytic baseline",
    fontsize=11,
)
fig.tight_layout(rect=(0, 0, 1, 0.94))

out = ROOT / "docs" / "figures" / "w55_dt_scan.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=150)
print(f"Wrote {out}")
