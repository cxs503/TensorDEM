#!/usr/bin/env python3
"""Generate publication figures for the T1 multi-seed calibration."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="papers/dem-granular-gas-sound-speed/data/t1_multiseed.json")
    p.add_argument("--out-dir", default="papers/dem-granular-gas-sound-speed/figures")
    args = p.parse_args()
    data = load(Path(args.data))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cases = ["primary", "dilute"]

    # Fig. 1: final particle configuration coloured by speed (the only spatial
    # field scientifically relevant to this equilibrium EOS calibration).
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), constrained_layout=True)
    for ax, case in zip(axes, cases):
        entry = data["cases"][case]["seed_results"][0]
        raw = load(REPO / entry["raw_path"])
        pos = np.asarray(raw["final_snapshot"]["positions_m"])
        vel = np.asarray(raw["final_snapshot"]["velocities_m_per_s"])
        speed = np.linalg.norm(vel, axis=1)
        sc = ax.scatter(pos[:, 0], pos[:, 1], c=speed, s=8, cmap="viridis",
                        vmin=0, vmax=max(2.5, float(np.percentile(speed, 99))))
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(0, raw["params"]["box_m"][0])
        ax.set_ylim(0, raw["params"]["box_m"][1])
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_title(f"{case.capitalize()}: seed {entry['seed']}, phi={raw['params']['area_fraction_phi']:.6g}")
        fig.colorbar(sc, ax=ax, label="speed [m/s]", shrink=0.86)
    fig.savefig(out / "fig1_particle_snapshots.png", dpi=170)
    plt.close(fig)

    # Fig. 2: per-seed statistics with hierarchical-bootstrap mean and 95% CI.
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), constrained_layout=True)
    for case in cases:
        c = data["cases"][case]
        seeds = np.asarray(c["seeds_reported"])
        cs = np.asarray([s["c_s_kinetic_pressure_ms"] for s in c["seed_results"]])
        z = np.asarray([s["Z_total"] for s in c["seed_results"]])
        ed = np.asarray([s["kinetic_energy_rel_drift"] for s in c["seed_results"]])
        md = np.asarray([s["momentum_max_rel_drift"] for s in c["seed_results"]])
        point = c["point_estimates"]
        boot = c["bootstrap"]
        axes[0, 0].plot(seeds, cs, "o-", label=f"{case} seeds")
        axes[0, 1].plot(seeds, z, "o-", label=f"{case} seeds")
        axes[1, 0].semilogy(seeds, np.maximum(ed, 1e-18), "o-", label=f"{case} seeds")
        axes[1, 1].semilogy(seeds, np.maximum(md, 1e-18), "o-", label=f"{case} seeds")
        for ax, key in ((axes[0, 0], "c_s"), (axes[0, 1], "Z")):
            b = boot[key]
            ax.axhspan(b["ci95_low"], b["ci95_high"], color="tab:blue" if case == "primary" else "tab:orange", alpha=0.10)
            ax.axhline(b["point_estimate"], color="tab:blue" if case == "primary" else "tab:orange", lw=1.2, alpha=0.8)
    axes[0, 0].axhline(data["reference"]["ideal_gas"]["value_ms"], color="k", ls="--", label="ideal sqrt(2)")
    axes[0, 0].set_ylabel("c_s [m/s]")
    axes[0, 0].set_title("Kinetic-pressure sound speed")
    axes[0, 1].set_ylabel("Z = P_total/(n k_B T)")
    axes[0, 1].set_title("Compressibility factor")
    for case, color in zip(cases, ["tab:blue", "tab:orange"]):
        phi = data["cases"][case]["geometry"]["area_fraction_phi"]
        zh = (1 + phi**2 / 8) / (1 - phi)**2
        axes[0, 1].axhline(zh, color=color, ls=":", lw=1.5, label=f"Henderson {case}")
    axes[1, 0].set_ylabel("relative kinetic-energy drift")
    axes[1, 0].set_title("Energy conservation")
    axes[1, 1].set_ylabel("max relative momentum drift")
    axes[1, 1].set_title("Momentum conservation")
    for ax in axes.flat:
        ax.set_xlabel("seed")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
    fig.savefig(out / "fig2_seed_statistics.png", dpi=170)
    plt.close(fig)

    # Fig. 3: raw traces show the block-correlated quantities used by the
    # bootstrap.  One representative primary seed is shown.
    entry = data["cases"]["primary"]["seed_results"][0]
    raw = load(REPO / entry["raw_path"])
    tr = raw["trace"]
    t = np.asarray(tr["time_s"])
    pk = np.asarray(tr["P_kinetic_N_per_m"])
    pc = np.asarray(tr["P_contact_N_per_m"])
    ke = np.asarray(tr["kinetic_energy_J"])
    pm = np.hypot(tr["momentum_x_kg_m_per_s"], tr["momentum_y_kg_m_per_s"])
    stride = max(1, len(t) // 1200)
    fig, axes = plt.subplots(4, 1, figsize=(10.5, 8.0), sharex=True, constrained_layout=True)
    axes[0].plot(t[::stride], pk[::stride], lw=0.8)
    axes[0].set_ylabel("P_kin [N/m]")
    axes[1].plot(t[::stride], pc[::stride], lw=0.8, color="tab:orange")
    axes[1].set_ylabel("P_contact [N/m]")
    axes[2].plot(t[::stride], ke[::stride] / ke[0], lw=0.8, color="tab:green")
    axes[2].set_ylabel("KE / KE_initial")
    axes[3].semilogy(t[::stride], np.maximum(pm[::stride], 1e-20), lw=0.8, color="tab:red")
    axes[3].set_ylabel("|p_total| [kg m/s]")
    axes[3].set_xlabel("measurement time [s]")
    fig.suptitle(f"Representative raw trace: primary seed {entry['seed']}")
    fig.savefig(out / "fig3_raw_traces.png", dpi=170)
    plt.close(fig)
    print(f"wrote figures to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
