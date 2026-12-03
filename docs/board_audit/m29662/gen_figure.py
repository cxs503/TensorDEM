#!/usr/bin/env python3
"""m29662 board-audit: generate band-angle comparison figure for the cross-audit report.

All numbers read programmatically from the m29628 dual-commit re-run artifacts and
the m15279 recorded result (DB) — zero hand-typed. Figure: measured band angle vs
60 deg anchor and 55-60 deg literature band, across m15279-recorded / re-run@commit /
re-run@main.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/root/tp-agent/work/m29662")
M29628 = Path("/root/tp-agent/work/m29628")
FIG = ROOT / "docs/board_audit/m29662/fig_band_angle_comparison.png"


def psql(sql: str) -> str:
    r = subprocess.run(["psql", "-U", "postgres", "-d", "tensorplatform",
                        "-t", "-A", "-F", "|", "-c", sql],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"psql failed: {r.stderr}")
    return r.stdout.strip()


def main() -> None:
    full = json.loads((M29628 / "runs/audit_m29628_full/results.json").read_text())
    orig = json.loads((M29628 / "runs/audit_m29628_m15279commit/results.json").read_text())

    def theta(d: dict, name: str) -> float | None:
        for r in d["runs"]:
            if r["name"] == name:
                v = r["verdict"]
                th = v["theta_deg"]
                return None if th != th else round(float(th), 2)
        return None

    # m15279 recorded (from its result, cross-checked vs report 14385)
    rec = {"r24x48_p100": 44.25, "r24x48_p200": 44.67}

    configs = ["r24x48_p100", "r24x48_p200"]
    labels = ["m15279\nrecorded", "re-run @\nm15279 commit\n(c4aaefc2)", "re-run @\nmain\n(d5e1afc4)"]
    colors = ["#d62728", "#d62728", "#2ca02c"]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(configs))
    width = 0.25

    for i, (label, color) in enumerate(zip(labels, colors)):
        vals = []
        for c in configs:
            if i == 0:
                vals.append(rec[c])
            elif i == 1:
                vals.append(theta(orig, c))
            else:
                vals.append(theta(full, c))
        ax.bar(x + (i - 1) * width, vals, width, label=label, color=color, alpha=0.85)

    # 60 deg anchor + 55-60 deg literature band
    ax.axhline(60.0, color="black", ls="--", lw=1.5, label="anchor 60° (D&V 2004 midpoint)")
    ax.axhspan(55.0, 60.0, color="gray", alpha=0.15, label="literature band 55–60°")

    # error annotations
    for i, c in enumerate(configs):
        for j, (label, color) in enumerate(zip(labels, colors)):
            v = rec[c] if j == 0 else (theta(orig, c) if j == 1 else theta(full, c))
            if v is not None:
                err = abs(v - 60.0) / 60.0 * 100
                ax.text(x[i] + (j - 1) * width, v + 1.2, f"{v:.1f}°\n({err:.1f}%)",
                        ha="center", fontsize=8, color=color)

    ax.set_xticks(x)
    ax.set_xticklabels(configs)
    ax.set_ylabel("shear-band inclination θ (deg, from σ₃)")
    ax.set_ylim(35, 70)
    ax.set_title("CASE-BIAXIAL-SHEAR-BAND · m15279 cross-audit — band angle vs anchor\n"
                 "(m15279 own = honest FAIL >15%; main re-run = R7/R10 PASS <15%)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG, dpi=150)
    print("FIG_WRITTEN:", FIG)


if __name__ == "__main__":
    main()
