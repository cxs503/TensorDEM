#!/usr/bin/env python3
"""m33431 R2 re-audit figures, generated from the FRESH re-run results.

fig1: c_s branches (kinetic-pressure vs total-pressure) for primary and
      dilute cases vs the exact ideal-gas reference sqrt(2) m/s.
fig2: Z = P_total/(n k_B T) vs phi: fresh re-run points (with block
      stderr) on the Henderson 2-D hard-disk EOS curve.
All numbers injected from artifacts/*.json (zero hand-copy).
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
ART = REPO / "artifacts" / "DEM-GRANULAR-GAS-SOUND-SPEED"
OUT = REPO / "docs" / "m33431" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

REF = math.sqrt(2.0)


def henderson_z(phi):
    return (1.0 + phi * phi / 8.0) / (1.0 - phi) ** 2


def main():
    p = json.loads((ART / "results.json").read_text())
    d = json.loads((ART / "results_dilute.json").read_text())

    # ---------------- fig1: c_s comparison ----------------
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=110)
    cases = [
        ("primary\nphi=0.0785 (cj13753)", p),
        ("dilute\nphi=7.85e-4 (cj13754)", d),
    ]
    x = np.arange(len(cases))
    w = 0.32
    kin = [c["sound_speed"]["c_s_kinetic_pressure_ms"] for _, c in cases]
    tot = [c["sound_speed"]["c_s_total_pressure_ms"] for _, c in cases]
    ax.bar(x - w / 2, kin, w, label=r"$c_s=\sqrt{2P_{kin}/\rho}$ (spec quantity)", color="#2b7bba")
    ax.bar(x + w / 2, tot, w, label=r"$c_s=\sqrt{2P_{tot}/\rho}$ (full momentum flux)", color="#d98e32")
    ax.axhline(REF, color="k", ls="--", lw=1.2, label=r"ref $\sqrt{2\,k_BT/m}=\sqrt{2}$ m/s")
    for xi, (k, t) in zip(x, zip(kin, tot)):
        ax.text(xi - w / 2, k + 0.015, f"{k:.4f}", ha="center", fontsize=8)
        ax.text(xi + w / 2, t + 0.015, f"{t:.4f}", ha="center", fontsize=8)
    ax.set_xticks(x, [c[0] for c in cases])
    ax.set_ylabel(r"$c_s$ (m/s)")
    ax.set_ylim(0, 1.75)
    ax.set_title("DEM-GRANULAR-GAS-SOUND-SPEED, m33431 fresh re-run (R2 re-audit)")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fig1_cs_compare.png")
    plt.close(fig)

    # ---------------- fig2: Z vs phi ----------------
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=110)
    phis = np.linspace(1e-4, 0.30, 300)
    ax.plot(phis, [henderson_z(q) for q in phis], "k-", lw=1.2,
            label="Henderson (1975) 2-D hard disk")
    ax.plot(phis, 1.0 + 2.0 * phis, "g--", lw=1.0, label=r"2nd virial $1+2\phi$")
    for c, lab in ((d, "dilute (cj13754)"), (p, "primary (cj13753)")):
        phi = c["geometry"]["area_fraction_phi"]
        z = c["pressure"]["Z_total"]
        se = c["pressure"]["Z_total_stderr"]
        ax.errorbar(phi, z, yerr=se, fmt="o", ms=7, capsize=4,
                    color="#c0392b" if c is p else "#1e8449", label=lab)
    ax.set_xscale("log")
    ax.set_xlabel(r"area fraction $\phi$ (log)")
    ax.set_ylabel(r"$Z = P_{tot}/(n k_B T)$")
    ax.set_title("Compressibility factor, fresh re-run vs 2-D hard-disk EOS")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_z_vs_phi.png")
    plt.close(fig)

    print("wrote", OUT / "fig1_cs_compare.png")
    print("wrote", OUT / "fig2_z_vs_phi.png")


if __name__ == "__main__":
    main()
