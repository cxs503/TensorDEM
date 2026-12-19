#!/usr/bin/env python3
"""Generate report figures for DEM-VIBRATING-BED-CONVECTION.

All numerical values are injected from ``results.json`` and ``final_state.npz``;
no benchmark result is hand-copied into this script.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--results",
        default=str(ROOT / "artifacts/DEM-VIBRATING-BED-CONVECTION/results.json"),
    )
    ap.add_argument(
        "--state",
        default=str(ROOT / "artifacts/DEM-VIBRATING-BED-CONVECTION/final_state.npz"),
    )
    ap.add_argument(
        "--output-dir", default=str(ROOT / "artifacts/DEM-VIBRATING-BED-CONVECTION")
    )
    args = ap.parse_args()

    result_path = pathlib.Path(args.results)
    out = pathlib.Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = json.loads(result_path.read_text())
    r = data["results"]
    p = data["params"]
    verdict = data["verdict"]["pass"]
    ref = float(r["v_conv_ref"])
    got = float(r["v_conv_got"])
    rel_error = float(r["rel_error"])
    tol = float(data["verdict"]["rel_tol"])

    # ---- Figure 1: time history ------------------------------------------------
    history = r.get("history", [])
    fig, ax = plt.subplots(figsize=(7, 4))
    if history:
        t = np.array([h["t"] for h in history])
        mean_abs = np.array([h["mean_abs_vx"] for h in history])
        coherent = np.array([h["coherent_roll_amp"] for h in history])
        ax.plot(t, mean_abs * 1e3, color="tab:blue", lw=1.2, label=r"mean $|v_x|$")
        ax.plot(
            t,
            coherent * 1e3,
            color="tab:orange",
            lw=1.2,
            label=r"coherent roll amplitude",
        )
        ax.axvline(
            0.5 * float(t[-1]), color="0.5", ls=":", label="measurement window start"
        )
    ax.axhline(
        ref * 1e3, color="tab:red", ls="--", lw=1.2, label=f"ref = {ref * 1e3:.1f} mm/s"
    )
    ax.set_xlabel("vibration time [s]")
    ax.set_ylabel("horizontal velocity [mm/s]")
    ax.set_title("DEM-VIBRATING-BED-CONVECTION: velocity history")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_velocity_history.png", dpi=160)
    plt.close(fig)

    # ---- Figure 2: coherent x-profile ------------------------------------------
    edges = np.array(r["vx_profile"]["edges"])
    mean_vx = np.array(r["vx_profile"]["mean_vx"])
    centers = 0.5 * (edges[:-1] + edges[1:])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(
        centers,
        mean_vx * 1e3,
        "o-",
        color="tab:blue",
        lw=1.5,
        ms=4,
        label="time-averaged mean $v_x$",
    )
    ax.axhline(0.0, color="k", lw=0.8)
    ax.axhline(
        ref * 1e3,
        color="tab:red",
        ls="--",
        lw=1.0,
        label=f"reference scale = {ref * 1e3:.1f} mm/s",
    )
    ax.axhline(-ref * 1e3, color="tab:red", ls="--", lw=1.0)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("mean $v_x$ [mm/s]")
    ax.set_title("Coherent horizontal-velocity profile")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_vx_profile.png", dpi=160)
    plt.close(fig)

    # ---- Figure 3: final particle field ----------------------------------------
    state_path = pathlib.Path(args.state)
    if state_path.exists():
        state = np.load(state_path)
        pos = state["pos"]
        vx = state["vel"][:, 0]
        radii = state["radii"]
        fig, ax = plt.subplots(figsize=(7, 3.2))
        sc = ax.scatter(
            pos[:, 0],
            pos[:, 1],
            c=vx * 1e3,
            s=np.maximum(4.0, radii * 2e4),
            cmap="coolwarm",
            vmin=-max(float(np.max(np.abs(vx))) * 1e3, 1e-9),
            vmax=max(float(np.max(np.abs(vx))) * 1e3, 1e-9),
            edgecolors="k",
            linewidths=0.15,
        )
        ax.set_xlim(0.0, float(p["box_m"]))
        ax.set_ylim(
            float(min(0.0, np.min(pos[:, 1]) - 0.005)),
            float(max(0.06, np.max(pos[:, 1]) + 0.005)),
        )
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_title("Final particle field coloured by $v_x$")
        fig.colorbar(sc, ax=ax, label="$v_x$ [mm/s]")
        fig.tight_layout()
        fig.savefig(out / "fig_particle_field.png", dpi=160)
        plt.close(fig)

    # ---- Figure 4: benchmark comparison ----------------------------------------
    fig, ax = plt.subplots(figsize=(5.5, 4))
    lo = ref * (1.0 - tol)
    hi = ref * (1.0 + tol)
    ax.axhspan(
        lo * 1e3,
        hi * 1e3,
        color="tab:green",
        alpha=0.15,
        label=f"PASS band [{lo * 1e3:.2f}, {hi * 1e3:.2f}] mm/s",
    )
    ax.bar(
        ["DEM $v_{conv}$", "reference"],
        [got * 1e3, ref * 1e3],
        color=["tab:blue", "tab:red"],
        width=0.5,
    )
    ax.set_ylabel("$v_{conv}$ [mm/s]")
    ax.set_title(
        f"{'PASS' if verdict else 'FAIL'}: got {got * 1e3:.4f} mm/s, ref {ref * 1e3:.1f} mm/s\n"
        f"relative error = {rel_error * 100:.2f}% (tolerance {tol * 100:.0f}%)"
    )
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_vconv_compare.png", dpi=160)
    plt.close(fig)

    print(f"wrote figures to {out}")


if __name__ == "__main__":
    main()
