#!/usr/bin/env python3
"""Generate R2 figures for DEM-SHEAR-CAMPBELL-R1B (all numbers from results.json).

Figures
-------
fig1_tau_vs_gdot.png            log-log tau vs gdot; n=2 Bagnold ref line, raw fit, gate markers
fig2_gates_vs_gdot.png          kinetic stress share + max overlap vs gdot with gate thresholds
fig3_velocity_field_gdot16.png  peculiar-velocity field snapshot at gdot=16 (re-run, same seed)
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
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensordem.elastic_limit_shear import ElasticLimitShearCase, simulate_plane_shear  # noqa: E402

OUT = REPO / "artifacts" / "DEM-SHEAR-CAMPBELL-R1B"


def main() -> None:
    res = json.loads((REPO / "artifacts" / "DEM-SHEAR-CAMPBELL-R1B" / "results.json").read_text())
    pts = res["points"]
    gd = np.array([p["gamma_dot"] for p in pts])
    ta = np.array([p["tau"] for p in pts])
    kin = np.array([p["kinetic_stress_share"] for p in pts])
    ov = np.array([p["max_overlap_ratio"] for p in pts])
    gate_all = [p["gates"]["all"] for p in pts]
    ref_n = res["fit"]["reference_value"]
    raw_n = float(np.polyfit(np.log(gd), np.log(ta), 1)[0])

    # ---- fig 1: tau vs gdot (log-log) -------------------------------------
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.loglog(gd, ta, "o", ms=7, color="tab:blue", label="DEM tau (spec params)")
    gref = np.array([1.0, 16.0])
    ax.loglog(gref, ta[0] * (gref / gd[0]) ** ref_n, "--", color="tab:red",
              label=f"Bagnold ref n = {ref_n:.0f}")
    ax.loglog(gref, ta[0] * (gref / gd[0]) ** raw_n, ":", color="tab:green",
              label=f"raw fit n = {raw_n:.2f} (ungated)")
    for i, (x, y, ok) in enumerate(zip(gd, ta, gate_all)):
        ax.annotate(f"g={gd[i]:.0f}\n{'PASS' if ok else 'FAIL'}", (x, y),
                    textcoords="offset points", xytext=(8, 6), fontsize=8)
    ax.set_xlabel("shear rate  $\\dot\\gamma$  (1/s)")
    ax.set_ylabel("shear stress  $\\tau$  (DEM units)")
    ax.set_title("DEM-SHEAR-CAMPBELL-R1B R2: 0/5 points pass both gates\n"
                 f"k$_n$=10000, $\\phi$=0.6  (kappa = 39-10000, elastic branch)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_tau_vs_gdot.png", dpi=140)
    plt.close(fig)

    # ---- fig 2: gates vs gdot ---------------------------------------------
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.semilogx(gd, kin, "s-", color="tab:purple", label="kinetic stress share")
    ax.semilogx(gd, ov, "^-", color="tab:orange", label="max overlap ratio")
    ax.axhline(0.5, color="tab:purple", ls="--", lw=1, label="kinetic gate >= 0.5")
    ax.axhline(0.1, color="tab:orange", ls="--", lw=1, label="overlap gate < 0.1")
    ax.set_xlabel("shear rate  $\\dot\\gamma$  (1/s)")
    ax.set_ylabel("dimensionless")
    ax.set_title("R2 gate diagnostics: kinetic share 0.10-0.23 (needs >= 0.5);\n"
                 "overlap exceeds 0.1 for $\\dot\\gamma$ >= 4")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_gates_vs_gdot.png", dpi=140)
    plt.close(fig)

    # ---- fig 3: velocity field snapshot at gdot=16 -------------------------
    p = pts[-1]
    case = ElasticLimitShearCase(
        n_particles=res["params"]["n_particles"],
        solid_fraction=res["params"]["phi"],
        kn=res["params"]["k_n"],
        shear_rate=p["gamma_dot"],
        size_ratio=res["params"]["size_ratio"],
        restitution=res["params"]["restitution"],
        friction=res["params"]["mu"],
        density=1.0,
        small_diameter=1.0,
        strain_total=res["params"]["strain_total"],
        strain_average_from=res["params"]["strain_from"],
        dt_factor=res["params"]["dt_factor"],
        seed=res["params"]["seed"],
    )
    r = simulate_plane_shear(case, verbose=False)
    st = r["final_state"]
    x, y, vx, vy, s = st["x"], st["y"], st["vx"], st["vy"], st["s"]
    # peculiar velocity (remove the SLLOD affine part: v_x - gdot*y)
    vx_p = vx - p["gamma_dot"] * y
    vy_p = vy
    speed = np.hypot(vx_p, vy_p)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4))
    sc = axes[0].scatter(x, y, c=speed, s=14, cmap="viridis")
    axes[0].set_xlabel("x"); axes[0].set_ylabel("y")
    axes[0].set_title(f"peculiar speed at $\\dot\\gamma$={p['gamma_dot']:.0f}")
    fig.colorbar(sc, ax=axes[0], label="|v - gdot*y|")
    ax2 = axes[1]
    ax2.semilogx(gd, kin, "s-", color="tab:purple", label="kinetic share")
    ax2.axhline(0.5, color="tab:purple", ls="--", lw=1)
    ax2.set_xlabel("$\\dot\\gamma$ (1/s)"); ax2.set_ylabel("share")
    ax2.set_title("inertial gate (>= 0.5) missed at all points")
    ax2.grid(True, alpha=0.3); ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_velocity_field_gdot16.png", dpi=140)
    plt.close(fig)

    print("figures written to", OUT)


if __name__ == "__main__":
    main()
