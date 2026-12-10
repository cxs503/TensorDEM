#!/usr/bin/env python3
"""Generate report figures for DEM-ICE-PLATE-FLEXURAL-WAVE (R2).

Runs the dry-lattice pilot (same params as run.py), records the probe
velocity time series, and writes:
  - artifacts/DEM-ICE-PLATE-FLEXURAL-WAVE/wave_propagation.png
  - artifacts/DEM-ICE-PLATE-FLEXURAL-WAVE/phase_speed_comparison.png
  - artifacts/DEM-ICE-PLATE-FLEXURAL-WAVE/timeseries.json
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from tensordem.dem3d import DEM3DConfig, IceDEM3D
from tensordem import lattice_elasticity3d as lattice

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "..", "artifacts", "DEM-ICE-PLATE-FLEXURAL-WAVE")


def main() -> int:
    os.makedirs(ART, exist_ok=True)
    R, E, nu, k = 0.01, 9e9, 0.3, 0.1
    a = 2.0 * R
    unit = lattice.periodic_elastic_constants(1.0, a)
    um = lattice.derived_moduli(unit["C11_Pa"], unit["C12_Pa"], unit["C44_Pa"])
    mf = um["E_Pa"] * a
    k_bond = lattice.bond_stiffness_for_target_modulus(E, a, mf)

    nx, ny, nz = 8, 6, 2
    cfg = DEM3DConfig(
        nx=nx, ny=ny, nz=nz, radius=R, density=917.0,
        bond_stiffness=k_bond, contact_stiffness=1e5,
        breaking_strain=0.015, shear_breaking_strain=0.075,
        contact_damping=5.0, dt=1.5e-7, device="cpu", geometry="box",
        fix_x_edges=False, fix_bottom=False,
        friction_coefficient=0.0, rolling_resistance_coefficient=0.0,
        restitution_coefficient=1.0, contact_model="linear",
    )
    dem = IceDEM3D(cfg)
    xs = dem.positions[:, 0].cpu().numpy()

    v_impulse = 0.1
    mask_left = dem.positions[:, 0] < 0.5 * a
    dem.velocities[mask_left, 2] = v_impulse

    p1, p2 = 0.03, 0.05
    idx1 = int(np.argmin(np.abs(xs - p1)))
    idx2 = int(np.argmin(np.abs(xs - p2)))
    x1, x2 = float(xs[idx1]), float(xs[idx2])
    dx = abs(x2 - x1)

    n_steps = 20000
    vz1 = np.zeros(n_steps); vz2 = np.zeros(n_steps); t = np.zeros(n_steps)
    for i in range(n_steps):
        dem.step()
        t[i] = dem.time
        vz1[i] = dem.velocities[idx1, 2].cpu().numpy()
        vz2[i] = dem.velocities[idx2, 2].cpu().numpy()

    t1 = float(t[np.argmax(np.abs(vz1))])
    t2 = float(t[np.argmax(np.abs(vz2))])
    c_meas = dx / (t2 - t1) if t2 > t1 else float("nan")

    D = E * 0.1 ** 3 / (12.0 * (1.0 - nu ** 2))
    c_ref = math.sqrt(9.81 * k + D * k ** 4 / 1025.0) / k
    c_dry = math.sqrt(D * k ** 2 / (917.0 * 0.1))

    # ---- Figure 1: probe velocity time series ----
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(t * 1e3, vz1, label=f"probe 1 (x={x1:.3f} m)", lw=1.5)
    ax.plot(t * 1e3, vz2, label=f"probe 2 (x={x2:.3f} m)", lw=1.5)
    ax.axvline(t1 * 1e3, color="C0", ls="--", alpha=0.6, label=f"crest t1={t1*1e3:.3f} ms")
    ax.axvline(t2 * 1e3, color="C1", ls="--", alpha=0.6, label=f"crest t2={t2*1e3:.3f} ms")
    ax.set_xlabel("time (ms)")
    ax.set_ylabel("vertical velocity $v_z$ (m/s)")
    ax.set_title("DEM-ICE-PLATE-FLEXURAL-WAVE: dry-lattice probe response\n"
                 "(96-particle bonded lattice, $\\rho_{ice}$=917 kg/m$^3$, no fluid added mass)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(ART, "wave_propagation.png"), dpi=150)
    plt.close(fig)

    # ---- Figure 2: phase-speed comparison ----
    fig, ax = plt.subplots(figsize=(7, 5))
    labels = ["Squire (1993)\nref (fluid-coupled)", "dry-plate\ntheory", "DEM3D\nmeasured"]
    vals = [c_ref, c_dry, c_meas]
    colors = ["#2ca02c", "#ff7f0e", "#d62728"]
    bars = ax.bar(labels, vals, color=colors, alpha=0.85)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.02,
                f"{v:.2f} m/s", ha="center", va="bottom", fontsize=9)
    ax.axhline(c_ref * 1.1, color="k", ls=":", lw=1, label="+10% tolerance")
    ax.axhline(c_ref * 0.9, color="k", ls=":", lw=1)
    ax.set_ylabel("phase speed $c$ (m/s)")
    ax.set_title("Phase speed at $k$=0.1: DEM3D vs reference\n"
                 "(rel. error = %.0f%% vs Squire 1993)" % (abs(c_meas - c_ref) / c_ref * 100))
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(ART, "phase_speed_comparison.png"), dpi=150)
    plt.close(fig)

    # ---- Save time series ----
    ts = {
        "t_s": t.tolist(), "vz1_m_s": vz1.tolist(), "vz2_m_s": vz2.tolist(),
        "t1_s": t1, "t2_s": t2, "c_meas_m_s": c_meas,
        "c_ref_m_s": c_ref, "c_dry_m_s": c_dry,
    }
    with open(os.path.join(ART, "timeseries.json"), "w") as fh:
        json.dump(ts, fh, indent=2)

    print(json.dumps({"c_meas": c_meas, "c_ref": c_ref, "c_dry": c_dry,
                      "fig1": "wave_propagation.png", "fig2": "phase_speed_comparison.png"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
