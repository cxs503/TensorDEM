#!/usr/bin/env python3
"""Generate the three report figures from multi_shape_sweep.json (zero hand-copy).

    PYTHONPATH=src python benchmarks/dem-ice-floe-archimedes/make_figures.py
"""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "artifacts")
os.makedirs(ART, exist_ok=True)
D = json.load(open(os.path.join(HERE, "multi_shape_sweep.json")))
CASES = D["cases"]
SHAPES = ["cube", "cylinder", "sphere"]
RATIOS = [0.7, 0.8, 0.9, 0.95]


def fig_draft():
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    x = range(len(CASES))
    ref = [c["draft_ref_m"] for c in CASES]
    got = [c["draft_solver_m"] for c in CASES]
    err = [c["draft_rel_err"] * 100.0 for c in CASES]
    ok = [c["draft_gate"] for c in CASES]
    ax.bar([i - 0.2 for i in x], ref, width=0.4, label="closed form (Archimedes)",
           color="#4878a8")
    ax.bar([i + 0.2 for i in x], got, width=0.4,
           label="solver (floe_rigid6dof static bisection)",
           color=["#2a9d8f" if o else "#e63946" for o in ok])
    for i, e in enumerate(err):
        ax.annotate(f"{e:.2e}", (i, max(ref[i], got[i]) * 1.02),
                    ha="center", fontsize=7)
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{c['shape'][:4]}\nr={c['density_ratio']:.2f}"
                        for c in CASES], fontsize=7)
    ax.set_ylabel("draft [m]")
    ax.set_title("Settled draft vs Archimedes, 3 shapes x 4 density ratios "
                 "(gate: 1%)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(ART, "fig_draft_sweep.png"), dpi=140)
    plt.close(fig)


def fig_roll():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4))
    stable = [c for c in CASES if c["roll_stable_ref"]]
    x = range(len(stable))
    tref = [c["roll_ref"]["T_closed_form_s"] for c in stable]
    tnum = [c["roll_T_num_s"] for c in stable]
    tdyn = [c["roll_T_dyn_s"] for c in stable]
    ax1.plot([0, max(tref) * 1.15], [0, max(tref) * 1.15], "k--", lw=0.8,
             label="parity")
    ax1.scatter(tref, tnum, s=45, color="#2a9d8f", zorder=3,
                label="static stiffness (solver)")
    if any(t is not None for t in tdyn):
        ax1.scatter([t for t, d in zip(tref, tdyn) if d is not None],
                    [d for d in tdyn if d is not None], s=45, marker="^",
                    color="#e76f51", zorder=3, label="dynamic free decay")
    for i, c in enumerate(stable):
        ax1.annotate(f"{c['case']}\n{c['roll_rel_err']*100:.2f}%",
                     (tref[i], tnum[i]), textcoords="offset points",
                     xytext=(6, 6), fontsize=6.5)
    ax1.set_xlabel("T closed form [s]")
    ax1.set_ylabel("T solver [s]")
    ax1.set_title("Roll period, stable cases (gate: 5%)")
    ax1.legend(fontsize=7)
    ax1.grid(alpha=0.3)

    gm = {(c["shape"], c["density_ratio"]): c["roll_ref"]["GM_m"] for c in CASES}
    for i, sh in enumerate(SHAPES):
        for j, r in enumerate(RATIOS):
            g = gm[(sh, r)]
            col = "#2a9d8f" if g > 0 else "#e63946"
            ax2.add_patch(plt.Rectangle((j, 2 - i), 1, 1, facecolor=col,
                                        edgecolor="w"))
            ax2.text(j + 0.5, 2 - i + 0.5,
                     f"GM={g:+.4f} m\n{'stable' if g > 0 else 'UNSTABLE'}",
                     ha="center", va="center", fontsize=7)
    ax2.set_xlim(0, 4)
    ax2.set_ylim(0, 3)
    ax2.set_xticks([j + 0.5 for j in range(4)])
    ax2.set_xticklabels([f"r={r:.2f}" for r in RATIOS])
    ax2.set_yticks([2 - i + 0.5 for i in range(3)])
    ax2.set_yticklabels(SHAPES)
    ax2.set_title("Stability map (closed form, predeclared)")
    fig.tight_layout()
    fig.savefig(os.path.join(ART, "fig_roll_sweep.png"), dpi=140)
    plt.close(fig)


def fig_four_way():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4))
    labels = ["A closed form", "B simpson", "C prod. anchor", "D force bal."]
    for i, c in enumerate(CASES):
        rw = c["draft_ref_four_way"]
        ax1.plot(labels, [rw[k] - c["draft_ref_m"] for k in
                          ("A_closed_form", "B_simpson", "C_production_anchor",
                           "D_force_balance")],
                  marker="o", ms=3, label=c["case"])
    ax1.axhline(0.0, color="k", lw=0.8)
    ax1.set_ylabel("path value - adopted [m]")
    ax1.set_title("Draft reference: four-way spread")
    ax1.legend(fontsize=5.5, ncol=2)
    ax1.grid(alpha=0.3)

    import math
    stable = [c for c in CASES if c["roll_stable_ref"]]
    for i, c in enumerate(stable):
        rw = c["roll_ref"]
        t_b = (2.0 * math.pi * math.sqrt(
            rw["I_G_kg_m2"] / (1000.0 * 9.81 * rw["V_sub_m3"] * rw["GM_B_m"]))
            if rw["GM_B_m"] > 0 else None)
        vals = [rw["T_closed_form_s"], t_b,
                rw["T_energy_method_s"], rw["T_moment_method_s"]]
        ax2.plot(["A metacentric", "B metacenter", "C energy", "D moment"],
                 [v - rw["T_closed_form_s"] for v in vals],
                 marker="o", ms=3, label=c["case"])
    ax2.axhline(0.0, color="k", lw=0.8)
    ax2.set_ylabel("path value - adopted [s]")
    ax2.set_title("Roll-period reference: four-way spread (stable cases)")
    ax2.legend(fontsize=6.5, ncol=2)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(ART, "fig_four_way_refs.png"), dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    fig_draft()
    fig_roll()
    fig_four_way()
    print("figures written to", ART)
