#!/usr/bin/env python3
"""Generate R2 (m33415) report figures for DEM-GRANULAR-GAS-SOUND-SPEED.

All numbers are injected from the JSON artifacts (zero hand-copy):
  artifacts/DEM-GRANULAR-GAS-SOUND-SPEED/results.json        (R2 primary)
  artifacts/DEM-GRANULAR-GAS-SOUND-SPEED/results_dilute.json (R2 dilute)
  artifacts/DEM-GRANULAR-GAS-SOUND-SPEED/results_kn1e2.json  (R1 kn-sensitivity)
  artifacts/DEM-GRANULAR-GAS-SOUND-SPEED/results_kn1e4.json  (R1 kn-sensitivity)
  artifacts/DEM-GRANULAR-GAS-SOUND-SPEED/field_snapshot.npz  (short local run, viz only)
Outputs (78 dpi, payload-safe):
  artifacts/DEM-GRANULAR-GAS-SOUND-SPEED/fig1_cs_compare.png
  artifacts/DEM-GRANULAR-GAS-SOUND-SPEED/fig2_z_vs_phi.png
  artifacts/DEM-GRANULAR-GAS-SOUND-SPEED/fig3_velocity_field.png
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ART = REPO / "artifacts" / "DEM-GRANULAR-GAS-SOUND-SPEED"
DPI = 78


def load(name: str) -> dict:
    return json.loads((ART / name).read_text())


def henderson_z(phi: float) -> float:
    return (1.0 + phi * phi / 8.0) / (1.0 - phi) ** 2


def main() -> None:
    prim = load("results.json")
    dil = load("results_dilute.json")
    kn1e2 = load("results_kn1e2.json")
    kn1e4 = load("results_kn1e4.json")

    ref = prim["sound_speed"]["c_s_reference_ideal_gas_ms"]
    tol = 0.05

    # ------------------------------------------------------------------ fig 1
    rows = [
        ("dilute phi=7.85e-4\n(R2 fresh)", dil, "tab:blue"),
        ("primary phi=0.0785\n(R2 fresh)", prim, "tab:red"),
        ("kn=1e2\n(R1)", kn1e2, "tab:orange"),
        ("kn=1e4\n(R1)", kn1e4, "tab:purple"),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    x = np.arange(len(rows))
    w = 0.38
    kin = [r[1]["sound_speed"]["c_s_kinetic_pressure_ms"] for r in rows]
    tot = [r[1]["sound_speed"]["c_s_total_pressure_ms"] for r in rows]
    ax.bar(x - w / 2, kin, w, label="c_s = sqrt(2 P_kin/rho) (spec quantity)", color="tab:blue")
    ax.bar(x + w / 2, tot, w, label="c_s = sqrt(2 P_tot/rho) (full momentum flux)", color="tab:gray")
    ax.axhline(ref, color="k", ls="--", lw=1.2, label=f"ref sqrt(2 kT/m) = {ref:.4f} m/s")
    ax.axhspan(ref * (1 - tol), ref * (1 + tol), color="g", alpha=0.12, label="5 % tolerance band")
    for xi, (k, t) in enumerate(zip(kin, tot)):
        ax.text(xi - w / 2, k + 0.01, f"{k:.4f}", ha="center", fontsize=7)
        ax.text(xi + w / 2, t + 0.01, f"{t:.4f}", ha="center", fontsize=7)
    ax.set_xticks(x, [r[0] for r in rows], fontsize=8)
    ax.set_ylabel("c_s [m/s]")
    ax.set_title("DEM-GRANULAR-GAS-SOUND-SPEED R2: sound speed vs ideal-gas reference")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(ART / "fig1_cs_compare.png", dpi=DPI)
    plt.close(fig)

    # ------------------------------------------------------------------ fig 2
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    phis = np.linspace(0.0, 0.09, 200)
    ax.plot(phis, [henderson_z(p) for p in phis], "k-", lw=1.4,
            label="Henderson 2-D hard disk Z(phi)")
    ax.plot(phis, 1 + 2 * phis, "g--", lw=1.2, label="second virial 1 + 2 phi")
    pts = [
        (dil, "dilute (R2)", "tab:blue"),
        (prim, "primary (R2)", "tab:red"),
        (kn1e2, "kn=1e2 (R1)", "tab:orange"),
        (kn1e4, "kn=1e4 (R1)", "tab:purple"),
    ]
    for d, lab, c in pts:
        phi = d["geometry"]["area_fraction_phi"]
        zt = d["pressure"]["Z_total"]
        se = d["pressure"]["Z_total_stderr"]
        ax.errorbar(phi, zt, yerr=se, fmt="o", color=c, capsize=3, ms=6, label=lab)
    ax.set_xlabel("area fraction phi [-]")
    ax.set_ylabel("Z = P_total / (n k_B T) [-]")
    ax.set_title("Compressibility factor vs area fraction (measured vs hard-disk EOS)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ART / "fig2_z_vs_phi.png", dpi=DPI)
    plt.close(fig)

    # ------------------------------------------------------------------ fig 3
    snap = np.load(ART / "field_snapshot.npz")
    pos, vel = snap["pos"], snap["vel"]
    lx = ly = 1.0
    grid = 40
    vx = np.full((grid, grid), np.nan)
    vy = np.full((grid, grid), np.nan)
    cnt = np.zeros((grid, grid))
    ix = np.minimum((pos[:, 0] / lx * grid).astype(int), grid - 1)
    iy = np.minimum((pos[:, 1] / ly * grid).astype(int), grid - 1)
    np.add.at(vx, (iy, ix), vel[:, 0])
    np.add.at(vy, (iy, ix), vel[:, 1])
    np.add.at(cnt, (iy, ix), 1.0)
    m = cnt > 0
    vx[m] /= cnt[m]
    vy[m] /= cnt[m]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0))
    vmax = float(np.nanmax(np.abs(vx)))
    for axp, f, t in [(axes[0], vx, "v_x [m/s]"), (axes[1], vy, "v_y [m/s]")]:
        im = axp.pcolormesh(np.linspace(0, lx, grid + 1), np.linspace(0, ly, grid + 1),
                            f.T, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto")
        axp.set_title(t, fontsize=9)
        axp.set_xlabel("x [m]")
        axp.set_ylabel("y [m]")
        fig.colorbar(im, ax=axp, fraction=0.046)
    fig.suptitle("Velocity field snapshot (short local equilibration, same engine/params/seed)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(ART / "fig3_velocity_field.png", dpi=DPI)
    plt.close(fig)
    print("wrote fig1/fig2/fig3 to", ART)


if __name__ == "__main__":
    main()
