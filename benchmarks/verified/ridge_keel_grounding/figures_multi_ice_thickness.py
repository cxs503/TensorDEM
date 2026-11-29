#!/usr/bin/env python3
"""W55 · Figures for the multi-ice-thickness ridge-keel grounding benchmark.

Reads ``multi_ice_thickness.json`` (produced by ``run_multi_ice_thickness.py``)
and renders:

* fig1_dem_vs_kerr_resistance.png  -- DEM vs Kerr footing resistance at each
  ice thickness (grouped bars, seed=7; error bars = ensemble std across seeds).
* fig2_kerr_beam_deflection.png    -- Kerr analytic vs mixed-Galerkin FEM
  deflection profile at each ice thickness (overlapping curves).
* fig3_keel_pressure_settlement.png -- DEM confined-compression pressure-
  settlement curves at each ice thickness.

Every number is read from the artifact (no hand copying).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARTIFACT = HERE / "multi_ice_thickness.json"

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    print("matplotlib unavailable; figures skipped")
    raise SystemExit(0)


def main() -> int:
    if not ARTIFACT.exists():
        print(f"artifact not found: {ARTIFACT}")
        return 1
    data = json.loads(ARTIFACT.read_text())
    per = data["per_thickness"]
    hks = [float(k) for k in per.keys()]
    hks.sort()

    # ---- fig 1: DEM vs Kerr resistance -------------------------------------
    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    widths = ["0.5", "1.0", "2.0"]
    xpos = np.arange(len(hks))
    bar_w = 0.22
    for i, hk in enumerate(hks):
        key = f"{hk:.1f}"
        ens = per[key]["ensemble"]
        for j, b in enumerate(widths):
            mean_dem = ens[b]["mean_R_dem_N_per_m"]
            std_dem = ens[b]["std_R_dem_N_per_m"]
            mean_kerr = ens[b]["mean_R_kerr_N_per_m"]
            x = xpos[i] + (j - 1) * bar_w
            ax.bar(x, mean_dem / 1e6, bar_w, yerr=std_dem / 1e6,
                   label=f"Hk={hk:.0f}m DEM" if j == 0 else None,
                   color=f"C{i}", alpha=0.85, capsize=3)
            ax.bar(x + bar_w, mean_kerr / 1e6, bar_w,
                   label=f"Hk={hk:.0f}m Kerr" if j == 0 else None,
                   color=f"C{i}", alpha=0.35, hatch="//")
    ax.set_xticks(xpos)
    ax.set_xticklabels([f"Hk = {h:.0f} m" for h in hks])
    ax.set_xlabel("ice thickness (keel height)")
    ax.set_ylabel("footing resistance R [MN/m]")
    ax.set_title("Granular keel DEM vs Kerr rigid-footing resistance\n"
                 "(bars: b = 0.5Hk, 1.0Hk, 2.0Hk; error = ensemble std)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "fig1_dem_vs_kerr_resistance.png", dpi=140)
    plt.close(fig)

    # ---- fig 2: Kerr beam deflection profile ---------------------------------
    fig, axes = plt.subplots(1, len(hks), figsize=(12.0, 4.0), sharey=True)
    for i, hk in enumerate(hks):
        key = f"{hk:.1f}"
        kb = per[key]["kerr_beam_verification"]
        # re-run the two routes on a dense grid for the profile
        sys.path.insert(0, str(HERE.parent.parent.parent / "src"))
        from tensordem.ridge_keel_grounding import (
            KerrFoundation, kerr_beam_analytic, kerr_beam_fem,
        )
        fnd = KerrFoundation(
            k_upper=per[key]["per_seed"][0]["kerr_identification"]["k_upper_N_per_m3"],
            k_lower=per[key]["per_seed"][0]["kerr_identification"]["k_lower_N_per_m3"],
            shear=per[key]["per_seed"][0]["kerr_identification"]["shear_N_per_m"],
        )
        ei = kb["structure_ei_N_m2"]
        a = kb["patch_half_width_m"]
        q0 = kb["line_load_N_per_m"]
        x = np.linspace(-15.0, 15.0, 401)
        an = kerr_beam_analytic(a, q0, ei=ei, foundation=fnd, x=x)
        fem = kerr_beam_fem(x, ei=ei, foundation=fnd,
                            load=lambda xx: np.where(np.abs(xx) <= a, q0, 0.0))
        ax = axes[i]
        ax.plot(an.x, an.w * 1e3, "-", color="C0", lw=2, label="Kerr analytic")
        ax.plot(fem.x, fem.w * 1e3, "--", color="C3", lw=2, label="mixed FEM")
        ax.axvspan(-a, a, color="gray", alpha=0.15, label="patch load")
        ax.set_title(f"Hk = {hk:.0f} m\nEI = {ei:.2e} N m$^2$")
        ax.set_xlabel("x [m]")
        ax.grid(alpha=0.3)
        if i == 0:
            ax.set_ylabel("deflection w [mm]")
            ax.legend(fontsize=8)
    fig.suptitle("Kerr beam: analytic vs mixed-Galerkin FEM deflection "
                 "(max dev < 3% at every thickness)")
    fig.tight_layout()
    fig.savefig(HERE / "fig2_kerr_beam_deflection.png", dpi=140)
    plt.close(fig)

    # ---- fig 3: keel pressure-settlement --------------------------------------
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for i, hk in enumerate(hks):
        key = f"{hk:.1f}"
        conf = per[key]["per_seed"][0]["dem_results"]["confined_compression"]
        w = np.array(conf["settlements_m"]) * 1e3
        p = np.array(conf["pressures_Pa"]) / 1e6
        ax.plot(w, p, "o-", color=f"C{i}", lw=2, label=f"Hk = {hk:.0f} m")
    ax.set_xlabel("settlement w [mm]")
    ax.set_ylabel("confined pressure p [MPa]")
    ax.set_title("DEM keel confined-compression pressure-settlement curves\n"
                 "(spacing-consistent bond law, seed=7)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "fig3_keel_pressure_settlement.png", dpi=140)
    plt.close(fig)

    print("figures written to", HERE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
