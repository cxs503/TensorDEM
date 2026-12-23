#!/usr/bin/env python
"""DEM-PLANE-SHEAR-MUI-THIN — benchmark figures (zero hand-copy: all numbers
read from results.json; the law is re-evaluated from the archived constants).

Outputs (into the same directory as results.json):
  fig_mu_i.png   — mu_wall(I) vs archived da Cruz law, 10 % band, judged point
  fig_phi_i.png  — phi_gap(I) vs thick/thin branch laws
  fig_i01_seeds.png — per-seed ordinates at the judged point I = 0.1
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "benchmarks" / "plane_shear_mu_i"))
from reference_archive import archived_law  # noqa: E402


def load(results_path: Path) -> dict:
    return json.loads(results_path.read_text())


def group_by_I(points):
    out = {}
    for p in points:
        out.setdefault(p["I_target"], []).append(p)
    for k in out:
        out[k].sort(key=lambda p: p["seed"])
    return out


def fig_mu(results: dict, out: Path) -> None:
    law = archived_law()
    byI = group_by_I(results["points"])
    Is = sorted(byI)
    Igrid = np.linspace(0.0, 0.22, 120)
    mu_law = law.mu_min + law.b * Igrid
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=140)
    ax.plot(Igrid, mu_law, "k-", lw=2,
            label="archived da Cruz 2005: $\\mu=0.22+1.00\\,I$")
    ax.fill_between(Igrid, 0.9 * mu_law, 1.1 * mu_law, color="0.85",
                    label="$\\pm10\\%$ band")
    for I in Is:
        rows = byI[I]
        m = np.mean([r["mu_wall"] for r in rows])
        s = np.std([r["mu_wall"] for r in rows], ddof=1) if len(rows) > 1 else 0.0
        judged = abs(I - 0.1) < 1e-12
        ax.errorbar([I], [m], yerr=[s], fmt="o", ms=7,
                    color="tab:red" if judged else "tab:blue",
                    capsize=4, lw=1.5,
                    label=f"$I={I}$ (judged)" if judged else None)
    ax.axvline(0.2, color="0.6", ls=":", lw=1)
    ax.text(0.205, ax.get_ylim()[0] + 0.01, "law saturates $I\\gtrsim0.2$",
            fontsize=8, color="0.4")
    ax.set_xlabel("inertial number $I$ (nominal)")
    ax.set_ylabel("$\\mu_{wall}$ (pinned-row traction)")
    ax.set_title("2-D disk plane shear, thin 30-$d$ gap, $\\mu_p=0.4$, "
                 "$P=10^4$ Pa, $k_n=10^5$ N/m")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_phi(results: dict, out: Path) -> None:
    law = archived_law()
    byI = group_by_I(results["points"])
    Is = sorted(byI)
    Igrid = np.linspace(0.0, 0.22, 120)
    phi_thick = law.nu_max - law.a * Igrid
    phi_thin = (law.nu_max - 0.03) - law.a * Igrid  # thin branch: nu_max 0.78
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=140)
    ax.plot(Igrid, phi_thick, "k-", lw=2,
            label="thick branch: $\\phi=0.81-0.30\\,I$ (spec ref)")
    ax.plot(Igrid, phi_thin, "k--", lw=1.5,
            label="thin branch: $\\phi=0.78-0.30\\,I$ (da Cruz 2005, $\\mu=0.4$)")
    ax.fill_between(Igrid, 0.9 * phi_thick, 1.1 * phi_thick, color="0.85",
                    label="$\\pm10\\%$ of spec ref")
    for I in Is:
        rows = byI[I]
        m = np.mean([r["phi_gap"] for r in rows])
        s = np.std([r["phi_gap"] for r in rows], ddof=1) if len(rows) > 1 else 0.0
        judged = abs(I - 0.1) < 1e-12
        ax.errorbar([I], [m], yerr=[s], fmt="s", ms=7,
                    color="tab:red" if judged else "tab:blue", capsize=4,
                    lw=1.5, label=f"$I={I}$ (judged)" if judged else None)
    ax.set_xlabel("inertial number $I$ (nominal)")
    ax.set_ylabel("$\\phi_{gap}$ (free-disk area fraction)")
    ax.set_title("2-D disk plane shear, thin 30-$d$ gap, $\\mu_p=0.4$, "
                 "$P=10^4$ Pa, $k_n=10^5$ N/m")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_i01(results: dict, out: Path) -> None:
    law = archived_law()
    at = [p for p in results["points"] if abs(p["I_target"] - 0.1) < 1e-12]
    at.sort(key=lambda p: p["seed"])
    ref_mu, ref_phi = law.mu(0.1), law.phi(0.1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 4.0), dpi=140)
    x = np.arange(len(at))
    a1.bar(x, [p["mu_wall"] for p in at], color="tab:blue", alpha=0.85)
    a1.axhline(ref_mu, color="k", lw=2, label=f"law $\\mu(0.1)={ref_mu}$")
    a1.axhspan(0.9 * ref_mu, 1.1 * ref_mu, color="0.85", label="$\\pm10\\%$")
    a1.set_xticks(x, [f"seed {p['seed']}" for p in at])
    a1.set_ylabel("$\\mu_{wall}$")
    a1.set_title("judged point $I=0.1$: wall traction")
    a1.legend(fontsize=8)
    a1.grid(alpha=0.3, axis="y")
    a2.bar(x, [p["phi_gap"] for p in at], color="tab:green", alpha=0.85)
    a2.axhline(ref_phi, color="k", lw=2, label=f"law $\\phi(0.1)={ref_phi}$")
    a2.axhspan(0.9 * ref_phi, 1.1 * ref_phi, color="0.85", label="$\\pm10\\%$")
    a2.set_xticks(x, [f"seed {p['seed']}" for p in at])
    a2.set_ylabel("$\\phi_{gap}$")
    a2.set_title("judged point $I=0.1$: gap area fraction")
    a2.legend(fontsize=8)
    a2.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main() -> int:
    results_path = HERE.parent.parent / "artifacts" / "DEM-PLANE-SHEAR-MUI-THIN" / "results.json"
    results = load(results_path)
    outdir = results_path.parent
    fig_mu(results, outdir / "fig_mu_i.png")
    fig_phi(results, outdir / "fig_phi_i.png")
    fig_i01(results, outdir / "fig_i01_seeds.png")
    print("wrote", outdir / "fig_mu_i.png")
    print("wrote", outdir / "fig_phi_i.png")
    print("wrote", outdir / "fig_i01_seeds.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
