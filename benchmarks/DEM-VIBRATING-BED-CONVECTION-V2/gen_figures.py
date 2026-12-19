#!/usr/bin/env python3
"""Generate publication-style figures from V2 result artifacts."""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "figure.dpi": 140,
            "savefig.bbox": "tight",
        }
    )


def generate(output: pathlib.Path, results: list[dict[str, Any]]) -> list[dict[str, str]]:
    _style()
    figures: list[dict[str, str]] = []
    for result in results:
        height = float(result["bed_height_m"])
        tag = f"h{height * 1000:.0f}mm"
        depth_dir = output / tag
        data = np.load(depth_dir / "convection_fields.npz")
        x, y = data["x"], data["y"]
        u, v = data["u"], data["v"]
        psi = data["streamfunction"]
        speed = np.hypot(u, v)
        xx, yy = np.meshgrid(x, y)
        ref = float(result["results"]["v_conv_ref_m_per_s"])
        got = float(result["results"]["v_conv_got_m_per_s"])

        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        filled = ax.contourf(xx * 1000.0, yy * 1000.0, speed, levels=24, cmap="viridis")
        cs = ax.contour(xx * 1000.0, yy * 1000.0, psi, levels=10, colors="white", linewidths=0.5)
        ax.clabel(cs, inline=True, fontsize=6, fmt="%.2e")
        skip = 3
        ax.quiver(
            (xx * 1000.0)[::skip, ::skip],
            (yy * 1000.0)[::skip, ::skip],
            u[::skip, ::skip],
            v[::skip, ::skip],
            color="white",
            scale=got if got > 0.0 else None,
            width=0.003,
        )
        for roll in result["results"]["rolls"]:
            ax.plot(roll["x_m"] * 1000.0, roll["y_m"] * 1000.0, "r+", ms=8, mew=1.5)
            ax.annotate(
                roll["direction"],
                (roll["x_m"] * 1000.0, roll["y_m"] * 1000.0),
                xytext=(4, 4),
                textcoords="offset points",
                color="white",
                fontsize=8,
            )
        ax.set(xlabel="x (mm)", ylabel="y (mm)", title=f"{tag}: integer-period-averaged convection field")
        fig.colorbar(filled, ax=ax, label="speed (m/s)")
        path = depth_dir / f"fig_velocity_field_{tag}.png"
        fig.savefig(path)
        plt.close(fig)
        figures.append({"name": path.name, "caption": f"{tag} 整周期平均速度场、流函数等值线与环心/旋向。", "path": str(path)})

        fig, ax = plt.subplots(figsize=(5.8, 3.6))
        sy = data["sidewall_y"] * 1000.0
        ax.plot(sy, data["sidewall_left_vz"] * 1000.0, "o-", ms=3, label="left wall")
        ax.plot(sy, data["sidewall_right_vz"] * 1000.0, "s-", ms=3, label="right wall")
        ax.axhspan((ref * 0.7) * 1000.0, (ref * 1.3) * 1000.0, color="C2", alpha=0.18, label="reference ±30%")
        ax.axhline(ref * 1000.0, color="C2", ls="--", lw=1, label="reference")
        ax.axhline(-ref * 1000.0, color="C2", ls="--", lw=1)
        ax.set(xlabel="height y (mm)", ylabel=r"period-averaged $v_z$ (mm/s)", title=f"{tag}: side-wall velocity profile")
        ax.grid(alpha=0.25)
        ax.legend(ncol=2)
        path = depth_dir / f"fig_sidewall_profile_{tag}.png"
        fig.savefig(path)
        plt.close(fig)
        figures.append({"name": path.name, "caption": f"{tag} 左右侧壁整周期平均竖直速度剖面与参考带。", "path": str(path)})

        history = result["history"]
        cycles = np.asarray([h["cycle"] for h in history])
        vconv = np.asarray([h["v_conv"] for h in history]) * 1000.0
        circ = np.asarray([h["max_abs_circulation"] for h in history])
        fig, axes = plt.subplots(2, 1, figsize=(6.4, 5.0), sharex=True)
        axes[0].plot(cycles, vconv, color="C0", lw=0.8)
        axes[0].axhline(got * 1000.0, color="C0", ls="--", lw=1, label="window mean")
        axes[0].axhspan(ref * 700.0, ref * 1300.0, color="C2", alpha=0.15, label="reference ±30%")
        axes[0].set(ylabel=r"$v_{conv}$ (mm/s)", title=f"{tag}: cycle-by-cycle stationarity")
        axes[0].legend(ncol=2)
        axes[1].plot(cycles, circ, color="C3", lw=0.8)
        axes[1].set(xlabel="measured cycle", ylabel=r"max $|\Gamma|$ (m$^2$/s)")
        for ax in axes:
            ax.grid(alpha=0.25)
        path = depth_dir / f"fig_time_history_{tag}.png"
        fig.savefig(path)
        plt.close(fig)
        figures.append({"name": path.name, "caption": f"{tag} 逐周期对流速度与最大环量，用于检验稳态而非瞬态。", "path": str(path)})

        final_pos = data["cycle_positions"][-1]
        final_vel = data["convection_velocities"][-1]
        fig, ax = plt.subplots(figsize=(6.4, 3.2))
        sc = ax.scatter(final_pos[:, 0] * 1000.0, final_pos[:, 1] * 1000.0, c=final_vel[:, 0] * 1000.0, s=5, cmap="coolwarm")
        ax.set(xlabel="x (mm)", ylabel="y (mm)", title=f"{tag}: final particles coloured by period-averaged $v_x$")
        fig.colorbar(sc, ax=ax, label=r"$v_x$ (mm/s)")
        path = depth_dir / f"fig_particle_field_{tag}.png"
        fig.savefig(path)
        plt.close(fig)
        figures.append({"name": path.name, "caption": f"{tag} 最终粒子位置与整周期平均水平速度，作为流场诊断的原始粒子证据。", "path": str(path)})

    heights = np.asarray([r["bed_height_m"] for r in results]) * 1000.0
    got = np.asarray([r["results"]["v_conv_got_m_per_s"] for r in results]) * 1000.0
    ref = np.asarray([r["results"]["v_conv_ref_m_per_s"] for r in results]) * 1000.0
    std = np.asarray([r["results"]["v_conv_stationarity"]["std"] for r in results]) * 1000.0
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    ax.errorbar(heights, got, yerr=std, fmt="o", capsize=4, label="DEM mean ± cycle std")
    ax.plot(heights, ref, "s--", label="Yamada–Katsuragi Eq. (7)")
    ax.fill_between(heights, 0.7 * ref, 1.3 * ref, color="C2", alpha=0.18, label="±30% gate")
    ax.set(xlabel="bed depth (mm)", ylabel=r"$v_{conv}$ (mm/s)", title="V2 depth sensitivity and reference comparison")
    ax.grid(alpha=0.25)
    ax.legend()
    path = output / "fig_depth_comparison.png"
    fig.savefig(path)
    plt.close(fig)
    figures.append({"name": path.name, "caption": "两个床深的实测对流速度、循环标准差与文献参考带。", "path": str(path)})
    (output / "figures.json").write_text(json.dumps(figures, indent=2))
    return figures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=pathlib.Path)
    args = parser.parse_args()
    results = [json.loads(path.read_text()) for path in sorted(args.output.glob("h*/results.json"))]
    generate(args.output, results)


if __name__ == "__main__":
    main()
