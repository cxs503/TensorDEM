#!/usr/bin/env python3
"""m35076 / F04: render the verification figures from metrics.json.

The cluster run (cj15398) completed sections 1-5 of
``scripts/m16794_wigley_hull_contact_audit.py`` and dumped
``artifacts/m35076_f04_hull_contact/metrics.json`` before the out-of-scope
restitution study (section 6) hit the job timeout, so the audit's own
``make_figures`` never ran.  This script renders the three in-scope figures
(a: force vs penetration, b: digitisation convergence, c: global parity)
directly from metrics.json -- no kernel computation, pure matplotlib.

Usage
-----
    python3 scripts/m35076_f04_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts" / "m35076_f04_hull_contact"
METRICS = ART / "metrics.json"

# (name, u, v) -- must match the audit script's ZONES
ZONES = (
    ("midship_side", 0.50, 0.70),
    ("fore_shoulder", 0.85, 0.50),
    ("aft_shoulder", 0.18, 0.50),
    ("bilge", 0.70, 0.25),
    ("keel", 0.50, 0.12),
    ("stem", 0.97, 0.60),
)


def main() -> None:
    m = json.loads(METRICS.read_text())
    made = []

    # (a) force vs penetration per zone, mesh vs analytic
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    rows = m["fine_mesh_zone_study"]["rows"]
    for name, _u, _v in ZONES:
        zr = [r for r in rows if r["zone"] == name and r["side"] == 1.0]
        pens = np.array([r["penetration_m"] for r in zr]) * 1e3
        ax.plot(pens, [r["f_ref_n"] for r in zr], "-", lw=1.4,
                label=f"{name} analytic")
        ax.plot(pens, [r["f_mesh_n"] for r in zr], "o", ms=3.2, mfc="none")
    ax.set_xlabel("penetration [mm]")
    ax.set_ylabel("contact force [N]")
    ax.set_title(f"Wigley hull, mesh {m['fine_mesh_zone_study']['mesh']['n_u']}x"
                 f"{m['fine_mesh_zone_study']['mesh']['n_v']} "
                 f"(open circles = mesh kernel, lines = analytic penalty)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6, ncol=2)
    p = ART / "fig_force_vs_penetration.png"
    fig.tight_layout()
    fig.savefig(p, dpi=100)
    plt.close(fig)
    made.append(p.name)

    # (b) convergence vs facet chord (log-log) with the sagitta prediction
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    res = m["facet_rule_study"]["resolutions"]
    chords = [r["worst"]["chord_m"] for r in res if r["worst"]]
    meas = [r["max_rel_err"] for r in res if r["worst"]]
    pred = [r["worst"]["pred_rel_err"] for r in res if r["worst"]]
    ax.loglog(np.array(chords) * 1e3, meas, "o-", label="measured max rel. error")
    ax.loglog(np.array(chords) * 1e3, pred, "s--",
              label=r"predicted $\kappa h^2/8\,/\,pen$ (directional)")
    ax.axhline(0.10, color="r", ls=":", lw=1, label="10 % F04 gate")
    ax.axhline(0.03, color="k", ls=":", lw=1, label="3 % acceptance")
    ax.set_xlabel("local facet chord [mm]")
    ax.set_ylabel("relative force error [-]")
    ax.set_title("Digitisation convergence on the ship-hull form")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    p = ART / "fig_resolution_convergence.png"
    fig.tight_layout()
    fig.savefig(p, dpi=100)
    plt.close(fig)
    made.append(p.name)

    # (c) parity plot: per-sphere force, mesh vs analytic
    fig, ax = plt.subplots(figsize=(5.0, 5.0))
    g = m["global_load_study"]
    fm = np.linalg.norm(np.asarray(g["f_mesh"]), axis=1)
    fa = np.linalg.norm(np.asarray(g["f_analytic"]), axis=1)
    ax.loglog(fa, fm, "o", ms=3, mfc="none")
    lim = [max(fa.min() * 0.8, 1e-3), fa.max() * 1.2]
    ax.plot(lim, lim, "k-", lw=1, label="exact")
    ax.set_xlabel("analytic penalty force [N]")
    ax.set_ylabel("mesh kernel force [N]")
    ax.set_title(f"Ice-floe cloud on the hull ({g['n_spheres']} spheres)\n"
                 f"global force error {g['global_rel_err']*100:.3f} %")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    p = ART / "fig_global_parity.png"
    fig.tight_layout()
    fig.savefig(p, dpi=100)
    plt.close(fig)
    made.append(p.name)

    print("figures:", ", ".join(made))


if __name__ == "__main__":
    main()
