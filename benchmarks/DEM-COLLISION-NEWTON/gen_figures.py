#!/usr/bin/env python3
"""Generate the DEM-COLLISION-NEWTON report figure: cradle energy/momentum trace.

Panel A: time evolution of KE / E_mech / P during the 5-ball cradle (primary
         case, k=5e5, dt=1e-6) -- KE dips as the contact spring stores energy,
         then recovers to E0 at the completion point (step 255).
Panel B: conservation ratios vs contact stiffness (k-sweep) and vs dt
         (dt-sweep) -- both stay within the 1% tolerance band.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from tensordem.dem3d import DEM3DConfig, IceDEM3D

RADIUS = 0.001
MASS = 0.001
DENSITY = MASS / (4.0 / 3.0 * math.pi * RADIUS ** 3)
V0 = 1.0
K = 5.0e5
DT = 1.0e-6


def build_cradle(k_n, dt):
    cfg = DEM3DConfig(
        nx=5, ny=2, nz=2, radius=RADIUS, density=DENSITY,
        contact_stiffness=k_n, contact_damping=0.0, drag=0.0,
        restitution_coefficient=1.0, contact_damping_model="restitution",
        fix_x_edges=False, fix_bottom=False,
        tool_gap=1.0e3, tool_speed=1.0e-9, dt=dt,
    )
    sim = IceDEM3D(cfg)
    sim.alive[:] = False
    sim.bonded[:] = False
    sim.velocities.zero_()
    sim.velocities[0, 0] = V0
    return sim


def trace():
    sim = build_cradle(K, DT)
    m = sim.config.mass
    P0 = float((sim.velocities * m).sum(dim=0)[0])
    E0 = float(sim.energy()["mechanical_energy_J"])
    times, ke_r, e_r, p_r = [], [], [], []
    for s in range(600):
        sim.step()
        if s % 5 == 0:
            P = float((sim.velocities * m).sum(dim=0)[0])
            KE = float(0.5 * m * (sim.velocities ** 2).sum())
            E = float(sim.energy()["mechanical_energy_J"])
            times.append(s * DT)
            ke_r.append(KE / E0)
            e_r.append(E / E0)
            p_r.append(P / P0)
    return times, ke_r, e_r, p_r


def main():
    results = json.loads(
        pathlib.Path("artifacts/DEM-COLLISION-NEWTON/results.json").read_text())
    times, ke_r, e_r, p_r = trace()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    # Panel A: time trace
    ax1.axhline(1.0, color="k", lw=0.8, ls="--", label="reference (1.0)")
    ax1.plot(times, ke_r, label="KE / E0", color="#1f77b4", lw=1.6)
    ax1.plot(times, e_r, label="E_mech / E0", color="#d62728", lw=1.6)
    ax1.plot(times, p_r, label="P / P0", color="#2ca02c", lw=1.6)
    ax1.axvspan(0, 255 * DT, color="gray", alpha=0.12,
                label="contact phase (0–255 steps)")
    ax1.set_xlabel("time (s)")
    ax1.set_ylabel("ratio to initial")
    ax1.set_title("(a) 5-ball cradle: KE / E_mech / P vs time\n"
                  "(k=5e5 N/m, dt=1e-6 s)")
    ax1.legend(fontsize=8, loc="center right")
    ax1.set_ylim(0.45, 1.05)

    # Panel B: sensitivity
    ks = [r["k_n_N_m"] for r in results["sensitivity_k_sweep"]]
    ek = [r["energy_conservation"] for r in results["sensitivity_k_sweep"]]
    mk = [r["momentum_conservation"] for r in results["sensitivity_k_sweep"]]
    dts = [r["dt_s"] for r in results["sensitivity_dt_sweep"]]
    ed = [r["energy_conservation"] for r in results["sensitivity_dt_sweep"]]
    md = [r["momentum_conservation"] for r in results["sensitivity_dt_sweep"]]

    ax2.axhspan(0.99, 1.01, color="green", alpha=0.15, label="1% tolerance band")
    ax2.axhline(1.0, color="k", lw=0.8, ls="--")
    ax2.plot(ks, [1 - v for v in ek], "o-", color="#d62728",
             label="|1 − E_mech/E0| (k-sweep)")
    ax2.plot(ks, [1 - v for v in mk], "s--", color="#2ca02c",
             label="|1 − P/E0| (k-sweep)")
    ax2.set_xscale("log")
    ax2.set_xlabel("contact stiffness k (N/m)")
    ax2.set_ylabel("conservation error")
    ax2.set_title("(b) conservation error vs k and dt")
    ax2.legend(fontsize=8, loc="upper left")
    ax2.set_ylim(-1e-4, 1.2e-3)

    # annotate dt points on the same axis (secondary x)
    ax2b = ax2.twiny()
    ax2b.plot(dts, [1 - v for v in ed], "x-", color="#9467bd",
              label="|1 − E_mech/E0| (dt-sweep)")
    ax2b.set_xscale("log")
    ax2b.set_xlabel("timestep dt (s)")
    ax2b.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    out = pathlib.Path("artifacts/DEM-COLLISION-NEWTON/fig_cradle.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
