#!/usr/bin/env python3
"""Generate the m30531 Bagnold n(phi) sweep figure (report ④).

Reads ``data/bagnold_phi_sweep.json`` (zero hand-copy) and produces:
  (a) n(phi) curve vs Bagnold inertial n=2 and R4 elastic n=0.217;
  (b) tau vs gamma_dot at each phi (log-log, the n-fit basis);
  (c) kinetic-stress-share vs phi (the kappa_c order parameter).

Output: ``data/fig_bagnold_phi_sweep.png``
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "bagnold_phi_sweep.json"

BAGNOLD_N = 2.0
R4_N = 0.217


def main() -> int:
    if not DATA.exists():
        print(f"missing {DATA} -- run bagnold_phi_sweep.py first")
        return 1
    d = json.loads(DATA.read_text())

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # ---- (a) n(phi) ---------------------------------------------------------
    ax = axes[0]
    phis = [c["phi"] for c in d["n_phi_curve"]]
    ns = [c["n"] for c in d["n_phi_curve"]]
    ax.plot(phis, ns, "o-", color="#1f77b4", lw=2, ms=8,
            label="this sweep (n = d ln τ / d ln γ̇)")
    ax.axhline(BAGNOLD_N, color="#d62728", ls="--", lw=1.5,
               label="Bagnold 1954 inertial n=2")
    ax.axhline(R4_N, color="#2ca02c", ls=":", lw=1.5,
               label="R4 elastic n=0.217 (phi=0.80)")
    # R1B point (phi=0.05, n=1.70) from the committed verdict
    ax.plot([0.05], [1.7014], "s", color="#9467bd", ms=9,
            label="R1B (phi=0.05, n=1.70)")
    ax.set_xlabel("area fraction φ")
    ax.set_ylabel("Bagnold exponent n")
    ax.set_title("(a) n(φ): elastic → inertial branch switch")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)

    # ---- (b) tau vs gamma_dot (log-log) -------------------------------------
    ax = axes[1]
    for phi in d["phi_levels"]:
        s = d["sweep"][f"phi{phi:.2f}"]
        gd = [p["gamma_dot"] for p in s["points"]]
        tau = [p["tau"] for p in s["points"]]
        ok = [p["gates"]["all"] for p in s["points"]]
        ax.plot(gd, tau, "o-", lw=1.5, ms=5,
                label=f"φ={phi:.2f}" + (" (gated)" if all(ok) else ""))
        # mark rejected points
        for g, t, o in zip(gd, tau, ok):
            if not o:
                ax.plot(g, t, "x", color="red", ms=8, mew=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("γ̇")
    ax.set_ylabel("τ")
    ax.set_title("(b) τ(γ̇) at each φ (n-fit basis)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")

    # ---- (c) kinetic-stress-share vs phi ------------------------------------
    ax = axes[2]
    # share at gdot=1 (kappa=5787) and at the highest gated gdot
    for phi in d["phi_levels"]:
        s = d["sweep"][f"phi{phi:.2f}"]
        gated = [p for p in s["points"] if p["gates"]["all"]]
        if not gated:
            continue
        g1 = next((p for p in gated if abs(p["gamma_dot"] - 1.0) < 1e-9), None)
        gmax = max(gated, key=lambda p: p["gamma_dot"])
        if g1:
            ax.plot(phi, g1["kinetic_stress_share"], "o", color="#1f77b4",
                    ms=7, label="γ̇=1 (κ=5787)" if phi == 0.4 else None)
        ax.plot(phi, gmax["kinetic_stress_share"], "s", color="#ff7f0e",
                ms=7, label=f"γ̇={gmax['gamma_dot']:.0f}" if phi == 0.4 else None)
    ax.axhline(0.5, color="#d62728", ls="--", lw=1.5,
               label="kinetic-share crossing (κ_c)")
    ax.set_xlabel("area fraction φ")
    ax.set_ylabel("kinetic stress share")
    ax.set_title("(c) kinetic-share order parameter")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out = HERE / "data" / "fig_bagnold_phi_sweep.png"
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
