#!/usr/bin/env python3
"""Generate the report figures for DEM-ENERGY-CONSERVATION-ELASTIC.

Figure 1: total mechanical energy E(t)/E0 vs time over the undamped elastic
          (Hertz) head-on collision -- the conservation curve (E(t)/E0 ~ 1.0
          throughout, with the O(dt) drift visible on a zoomed axis).
Figure 2: worst-case energy drift max_t |E(t)-E0|/E0 vs dt -- the 3-point
          dt-scan convergence (drift decreases monotonically with dt).

All numbers come from the shipped IceDEM3D solver trajectory (zero hand-copy).
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from tensordem.dem3d import DEM3DConfig, IceDEM3D

RADIUS = 0.001
DENSITY = 2500.0
YOUNG_MODULUS = 7.0e10
POISSON_RATIO = 0.23
V0 = 1.0
PARK = 1.0
GAP = 1.0e-6
DT_FACTOR_PRIMARY = 0.1
DT_FACTOR_SCAN = [0.4, 0.2, 0.1]


def pair_config(dt_factor: float) -> DEM3DConfig:
    params = dict(
        nx=2, ny=2, nz=2,
        radius=RADIUS, density=DENSITY,
        contact_model="hertz", young_modulus=YOUNG_MODULUS, poisson_ratio=POISSON_RATIO,
        contact_damping=0.0, drag=0.0, gravity=0.0,
        friction_coefficient=0.0,
        fix_bottom=False, fix_x_edges=False,
        tool_speed=1.0e-9, tool_gap=1.0e3,
    )
    base = DEM3DConfig(**params)
    return DEM3DConfig(**{**base.__dict__, "dt": dt_factor * base.recommended_dt})


def build_pair(cfg: DEM3DConfig) -> IceDEM3D:
    sim = IceDEM3D(cfg)
    sim.alive[:] = False
    sim.positions[0] = torch.tensor([-(RADIUS + GAP), 0.0, 0.0], dtype=sim.dtype)
    sim.positions[1] = torch.tensor([+(RADIUS + GAP), 0.0, 0.0], dtype=sim.dtype)
    for k in range(2, len(sim.positions)):
        sim.positions[k] = torch.tensor([PARK * (k - 1), PARK * (k - 1), 3.0 * PARK],
                                        dtype=sim.dtype)
    sim.velocities.zero_()
    sim.velocities[0, 0] = +V0
    sim.velocities[1, 0] = -V0
    return sim


def trajectory(dt_factor: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(t, E/E0, overlap) over the primary collision."""
    cfg = pair_config(dt_factor)
    sim = build_pair(cfg)
    e0 = sim.energy()
    E0 = e0["mechanical_energy_J"]
    ts, es, ovs = [], [], []
    in_contact = False
    while True:
        sim.step()
        e = sim.energy()
        ts.append(sim.time)
        es.append(e["mechanical_energy_J"] / E0)
        sep = float(torch.linalg.vector_norm(sim.positions[1] - sim.positions[0]))
        ovs.append(max(0.0, 2.0 * RADIUS - sep))
        if sep < 2.0 * RADIUS:
            in_contact = True
        elif in_contact:
            break
    return np.array(ts), np.array(es), np.array(ovs)


def main() -> None:
    out_dir = pathlib.Path(__file__).resolve().parent
    art_dir = pathlib.Path(__file__).resolve().parents[2] / "artifacts" / "DEM-ENERGY-CONSERVATION-ELASTIC"
    art_dir.mkdir(parents=True, exist_ok=True)

    # --- Figure 1: energy conservation trajectory --------------------------- #
    t, e, ov = trajectory(DT_FACTOR_PRIMARY)
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(t * 1e6, e, "b-", lw=1.5, label=r"$E(t)/E_0$ (KE + $U_{\rm hertz}$)")
    ax1.axhline(1.0, color="k", ls="--", lw=0.8, alpha=0.6, label="exact conservation (ref = 1)")
    ax1.set_xlabel(r"time $t$ [$\mu$s]")
    ax1.set_ylabel(r"$E(t)/E_0$  [dimensionless]")
    ax1.set_ylim(0.9985, 1.0015)
    ax1.legend(loc="upper right", fontsize=9)
    ax1.set_title("Undamped elastic (Hertz, e=1) head-on collision:\n"
                  "total mechanical energy conservation")
    ax1.grid(alpha=0.3)
    # contact window annotation
    t_contact = t[ov > 0]
    if len(t_contact):
        ax1.axvspan(t_contact[0] * 1e6, t_contact[-1] * 1e6, color="orange", alpha=0.15,
                    label="contact window")
    ax1.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(art_dir / "energy_trajectory.png", dpi=150)
    plt.close(fig)

    # --- Figure 2: energy drift vs dt (convergence) -------------------------- #
    results = json.loads((art_dir / "results.json").read_text())
    scan = results["dt_scan"]
    dts = [r["dt_s"] for r in scan]
    drifts = [r["energy_drift_max"] for r in scan]
    fig2, ax2 = plt.subplots(figsize=(7, 4.5))
    ax2.plot(dts, drifts, "ro-", lw=1.5, ms=7, label="measured drift")
    # O(dt) reference line through the finest point
    dts_arr = np.array(dts)
    drifts_arr = np.array(drifts)
    slope = drifts_arr[-1] / dts_arr[-1]
    ax2.plot(dts_arr, slope * dts_arr, "k--", lw=0.8, alpha=0.6,
             label=r"$O(\Delta t)$ reference (slope through finest point)")
    ax2.axhline(0.02, color="r", ls=":", lw=1.0, label="predeclared tolerance (2%)")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel(r"timestep $\Delta t$ [s]")
    ax2.set_ylabel(r"$\max_t |E(t)-E_0|/E_0$  [dimensionless]")
    ax2.set_title("Energy drift vs timestep (3-point dt scan)")
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3, which="both")
    fig2.tight_layout()
    fig2.savefig(art_dir / "energy_drift_vs_dt.png", dpi=150)
    plt.close(fig2)

    print(f"wrote {art_dir / 'energy_trajectory.png'}")
    print(f"wrote {art_dir / 'energy_drift_vs_dt.png'}")
    print(f"  drift sequence: {[f'{v:.4%}' for v in drifts]}")


if __name__ == "__main__":
    main()
