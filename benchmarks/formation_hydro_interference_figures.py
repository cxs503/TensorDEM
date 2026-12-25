"""Generate figures + JSON artifact for the formation hydrodynamic
interference benchmark (formation-ice-channel material gap).

Run from the repo root:

    python benchmarks/formation_hydro_interference_figures.py

Outputs (under papers/artifacts/w25/formation-ice-channel/):
    hydro_interference_cij_vs_spacing.png
    hydro_interference_field.png
    hydro_interference_results.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT / "src", REPO_ROOT / "benchmarks"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from tensordem.formation_hydro_interference import (  # noqa: E402
    HullBox,
    box_panels,
    coupling_coefficient,
    induced_velocity,
    solve_panels,
)
from formation_hydro_interference_benchmark import run_benchmark  # noqa: E402

OUT_DIR = REPO_ROOT / "papers" / "artifacts" / "w25" / "formation-ice-channel"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    hull = HullBox(length_m=80.0, beam_m=20.0, draught_m=4.0)
    speed = 1.0

    # --- Benchmark (all numbers come from here, zero hand-copy). ---
    bench = run_benchmark(hull, speed_m_s=speed)

    # --- C_ij(d) sweep for the figure (finer near field). ---
    spacings = [80.0, 120.0, 160.0, 240.0, 400.0, 800.0, 1600.0, 4000.0]
    sweep = coupling_coefficient(
        hull, speed_m_s=speed, spacings_m=spacings, n_x=8, n_b=4, n_d=2
    )
    d = np.array([r["spacing_m"] for r in sweep["rows"]])
    cij = np.array([r["C_ij"] for r in sweep["rows"]])

    # --- Figure 1: C_ij vs spacing (log-log) with 1/d^3 reference. ---
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=110)
    ax.loglog(d, np.abs(cij), "o-", color="tab:blue", lw=1.5, ms=5,
              label=r"panel $C_{ij}(d)$ (source-only Rankine)")
    d_ref = np.array([40.0, 4000.0])
    c_ref = np.abs(cij[0]) * (d_ref / d[0]) ** 3
    ax.loglog(d_ref, c_ref, "--", color="tab:red", lw=1.2,
              label=r"reference $1/d^{3}$ (dipole far field)")
    slope = bench["checks"]["scaling_law"]["slope"]
    ax.set_xlabel(r"longitudinal spacing $d$ [m]")
    ax.set_ylabel(r"$|C_{ij}(d)|$ [-]")
    ax.set_title(
        "Hydrodynamic interference coefficient, two-ship column\n"
        f"(L=80 m, B=20 m, V={speed} m/s; far-field slope {slope:.3f})"
    )
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "hydro_interference_cij_vs_spacing.png")
    plt.close(fig)

    # --- Figure 2: induced axial velocity field behind the lead ship. ---
    lead_panels = box_panels(hull, n_x=8, n_b=4, n_d=2)
    sigma_l = solve_panels(lead_panels, speed_m_s=speed)
    # Grid of field points behind the lead (x from -400 to -40, y -60..60).
    xs = np.linspace(-400.0, -40.0, 60)
    ys = np.linspace(-60.0, 60.0, 40)
    XX, YY = np.meshgrid(xs, ys)
    field = np.zeros_like(XX)
    for i in range(XX.shape[0]):
        for j in range(XX.shape[1]):
            u = induced_velocity(
                lead_panels, sigma_l, [(XX[i, j], YY[i, j], -2.0)]
            )
            field[i, j] = u[0, 0]
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=110)
    cs = ax.contourf(XX, YY, field, levels=20, cmap="RdBu_r")
    fig.colorbar(cs, ax=ax, label=r"induced axial velocity $u_x$ [m/s]")
    # Mark the follower position at d = 80 m (one ship length).
    ax.plot([-80.0], [0.0], "k*", ms=14, label="follower centre (d = 1 L)")
    ax.set_xlabel("x [m] (lead ship centred at 0, moves +x)")
    ax.set_ylabel("y [m]")
    ax.set_title(
        "Axial velocity induced by the lead ship at z = -2 m\n"
        "(source-only Rankine, free-surface image system)"
    )
    ax.legend(fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "hydro_interference_field.png")
    plt.close(fig)

    # --- JSON artifact (single source of truth for the report). ---
    artifact = {
        "case": "formation-ice-channel",
        "experiment": "hydrodynamic interference benchmark",
        "generated_by": "benchmarks/formation_hydro_interference_figures.py",
        "hull": bench["hull"],
        "speed_m_s": speed,
        "benchmark": bench,
        "cij_sweep": {
            "spacings_m": list(spacings),
            "C_ij": [float(v) for v in cij],
            "far_field_slope": bench["checks"]["scaling_law"]["slope"],
        },
        "field_snapshot": {
            "z_m": -2.0,
            "x_range_m": [float(xs[0]), float(xs[-1])],
            "y_range_m": [float(ys[0]), float(ys[-1])],
            "u_x_m_s": field.tolist(),
        },
    }
    out_json = OUT_DIR / "hydro_interference_results.json"
    out_json.write_text(json.dumps(artifact, indent=2))
    print("wrote", out_json)
    print("wrote", FIG_DIR / "hydro_interference_cij_vs_spacing.png")
    print("wrote", FIG_DIR / "hydro_interference_field.png")
    print("SUMMARY:", bench["summary"])


if __name__ == "__main__":
    main()
