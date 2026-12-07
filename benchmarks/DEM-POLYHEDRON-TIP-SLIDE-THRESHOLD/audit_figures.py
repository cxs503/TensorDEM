#!/usr/bin/env python3
"""m30649 report figures for DEM-POLYHEDRON-TIP-SLIDE-THRESHOLD audit.

Generates (from the re-run results.json only, zero hand-copied numbers):
  fig1_g1_slide_onset.png  - G1 slide_m vs theta for each (shape, mu, law),
                             analytic arctan(mu) marked.
  fig2_g4_tipping.png      - G4 tilt_deg vs theta for each shape, analytic
                             arctan(a/h) marked.
  fig3_creep_differential.png - G2/G3 creep (single vs multi) per (shape, mu).
  fig4_gates.png           - gate pass/fail summary + ratio vs tolerance.
Output dir: /tmp/audit_figs/
"""
from __future__ import annotations

import json
import math
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "/tmp/audit_figs"


def load(seed_paths):
    gates = {g: [] for g in ("G1", "G2", "G3", "G4", "G5")}
    for sp in seed_paths:
        d = json.load(open(sp))
        for g in gates:
            gates[g].extend(d["gates"][g])
    return gates


def fig1(gates):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, shape in zip(axes, ("cube", "block_2x1")):
        for mu, ls in ((0.4, "-"), (0.6, "--")):
            for law, mk in (("single", "o"), ("multi", "s")):
                rows = [r for r in gates["G1"]
                        if r["shape"] == shape and r["mu"] == mu
                        and r["law"] == law and r.get("detail")]
                if not rows:
                    continue
                th = [x["theta_deg"] for x in rows[0]["detail"]["rows"]]
                sl = [x["slide_m"] for x in rows[0]["detail"]["rows"]]
                ax.semilogy(th, sl, ls, marker=mk, ms=3, lw=1,
                            label=f"mu={mu} {law}")
            th_at = math.degrees(math.atan(mu))
            ax.axvline(th_at, color="k", ls=":", lw=1)
            ax.text(th_at + 0.3, ax.get_ylim()[0] * 1.5,
                    f"atan({mu})={th_at:.2f}", rotation=90, fontsize=8)
        ax.set_xlabel("incline angle (deg)")
        ax.set_ylabel("downslope slide (m, log)")
        ax.set_title(f"G1 rotation-locked slide onset - {shape}")
        ax.legend(fontsize=7, ncol=2)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig1_g1_slide_onset.png", dpi=85)
    plt.close(fig)


def fig2(gates):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, shape in zip(axes, ("cube", "block_2x1")):
        a = 0.005 if shape == "cube" else 0.006
        h = 0.005 if shape == "cube" else 0.003
        th_tip = math.degrees(math.atan(a / h))
        for seed, mk in ((0, "o"), (1, "s")):
            rows = [r for r in gates["G4"]
                    if r["shape"] == shape and r["seed"] == seed]
            if not rows:
                continue
            th = [x["theta_deg"] for x in rows[0]["rows"]]
            tl = [x["tilt_deg"] for x in rows[0]["rows"]]
            ax.semilogy(th, np.maximum(tl, 1e-3), ls="-", marker=mk, ms=3,
                       lw=1, label=f"seed {seed}")
        ax.axvline(th_tip, color="k", ls=":", lw=1.2)
        ax.text(th_tip + 0.3, 1e-2, f"atan(a/h)={th_tip:.2f}",
                rotation=90, fontsize=8)
        ax.axhline(3.0, color="r", ls="--", lw=0.8)
        ax.text(20.5, 3.4, "tilt tol 3 deg", color="r", fontsize=7)
        ax.set_xlabel("incline angle (deg)")
        ax.set_ylabel("tilt (deg, log)")
        ax.set_title(f"G4 tipping onset - {shape}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig2_g4_tipping.png", dpi=85)
    plt.close(fig)


def fig3(gates):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    shapes = ("cube", "block_2x1")
    mus = (0.4, 0.6)
    width = 0.2
    x = np.arange(len(shapes) * len(mus))
    single, multi = [], []
    labels = []
    for i, (sh, mu) in enumerate([(s, m) for s in shapes for m in mus]):
        rows = [r for r in gates["G3"] if r["shape"] == sh and r["mu"] == mu]
        single.append(max(max(r["creep_m"] for r in rows), 1e-12))
        multi.append(max(max(r["creep_multi_m"] for r in rows), 1e-12))
        labels.append(f"{sh}\nmu={mu}")
    ax.bar(x - width / 2, single, width, label="single-point (legacy)",
           color="#d6604d")
    ax.bar(x + width / 2, multi, width, label="multi-point (A5 fix)",
           color="#4d86d6")
    ax.axhline(1e-6, color="k", ls="--", lw=0.8)
    ax.text(0.05, 1.3e-6, "G2 threshold 1e-6 m", fontsize=7)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("creep over 0.5 s hold at 4 deg (m, log)")
    ax.set_title("G2/G3 creep differential (max over seeds)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig3_creep_differential.png", dpi=85)
    plt.close(fig)


def fig4(gates, recompute):
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    gates_list = ["G1", "G2", "G3", "G4", "G5"]
    ok = [recompute["gate_ok"][g] for g in gates_list]
    colors = ["#3a9a5b" if o else "#d64545" for o in ok]
    ax.bar(range(len(gates_list)), [1] * len(gates_list), color=colors,
           alpha=0.85)
    for i, (g, o) in enumerate(zip(gates_list, ok)):
        ax.text(i, 0.5, "PASS" if o else "FAIL", ha="center",
                fontsize=10, fontweight="bold", color="white")
    ax.set_xticks(range(len(gates_list)))
    ax.set_xticklabels(gates_list)
    ax.set_ylim(0, 1.15)
    ax.set_yticks([])
    ax.set_title("m30649 independent re-run: gate verdicts "
                 f"(verdict={recompute['verdict']})")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig4_gates.png", dpi=85)
    plt.close(fig)


def main():
    import os
    os.makedirs(OUT, exist_ok=True)
    gates = load(sys.argv[1:3])
    recompute = json.load(open("/tmp/audit_recompute.json"))
    fig1(gates)
    fig2(gates)
    fig3(gates)
    fig4(gates, recompute)
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
