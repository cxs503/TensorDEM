#!/usr/bin/env python3
"""Generate report figures for DEM-CLUMP-REPOSE-BAND-V2 (R2, m33504).

Reads artifacts/DEM-CLUMP-REPOSE-BAND-V2/results.json (and per-case .npz final
states) and emits PNG figures for the mission report.  All numbers are read
from the JSON/npz artifacts (zero hand-copy).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts" / "DEM-CLUMP-REPOSE-BAND-V2"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ART
OUT.mkdir(parents=True, exist_ok=True)

REF_CLUMP = 30.0
REF_SPHERE = 22.0
BAND = (25.0, 35.0)
REL_TOL = 0.2


def load():
    d = json.loads((ART / "results.json").read_text())
    return d


def row_by(d, shape, n, seed):
    for r in d["rows"]:
        if r["shape"] == shape and r["n_particles"] >= n and r["seed"] == seed:
            return r
    return None


def fig_pile(d, tag="clump_n2000_seed0"):
    """Final-state pile profile + measured envelope angle for the primary case."""
    r = row_by(d, "clump", 2000, 0)
    if r is None:
        return None
    npz = ART / f"positions_clump_n{r['n_particles']}_seed{r['seed']}.npz"
    if not npz.exists():
        return None
    z = np.load(npz)
    pos = z["positions"]
    x, y, zc = pos[:, 0], pos[:, 1], pos[:, 2]
    # radial profile: max height per radial bin
    rr = np.hypot(x, y)
    rmax = float(rr.max())
    nb = 60
    edges = np.linspace(0, rmax, nb + 1)
    hmax = np.full(nb, np.nan)
    for i in range(nb):
        m = (rr >= edges[i]) & (rr < edges[i + 1])
        if m.any():
            hmax[i] = zc[m].max()
    rc = 0.5 * (edges[:-1] + edges[1:])
    # envelope angle from the outer flank (where height falls off)
    valid = ~np.isnan(hmax)
    # fit a line to the descending flank (outer 40%)
    idx = np.where(valid)[0]
    flank = idx[int(len(idx) * 0.55):]
    if len(flank) >= 3:
        coef = np.polyfit(rc[flank], hmax[flank], 1)
        angle = float(np.degrees(np.arctan(abs(coef[0]))))
    else:
        angle = r.get("angle_profile_deg") or 0.0
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.scatter(x, zc, s=2.2, c="tab:blue", alpha=0.35, label="clump COM (final)")
    ax.plot(rc, hmax, "k-", lw=2, label="upper envelope h(r)")
    if len(flank) >= 3:
        xf = np.linspace(rc[flank[0]], rc[flank[-1]], 50)
        ax.plot(xf, np.polyval(coef, xf), "r--", lw=2,
                label=f"flank fit  θ={angle:.1f}°")
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_xlabel("radial distance r (m)")
    ax.set_ylabel("height z (m)")
    ax.set_title("Primary clump pile (n=2000, seed 0) — final state + envelope")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p = OUT / "fig_pile_profile.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return str(p)


def fig_comparison(d):
    """Bar comparison: clump vs sphere vs reference band/anchor."""
    cl = row_by(d, "clump", 2000, 0)
    cl1 = row_by(d, "clump", 2000, 1)
    sp = row_by(d, "sphere", 2000, 0)
    clump_vals = [r["angle_profile_deg"] for r in (cl, cl1)
                 if r and r.get("angle_profile_deg") is not None]
    sphere_vals = [sp["angle_profile_deg"]] if sp and sp.get("angle_profile_deg") is not None else []
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.axhspan(BAND[0], BAND[1], color="tab:green", alpha=0.18,
               label="registered clump band 25–35°")
    ax.axhline(REF_CLUMP, color="tab:green", ls="--", lw=1.4,
               label="clump anchor 30°")
    ax.axhline(REF_SPHERE, color="tab:orange", ls="--", lw=1.4,
               label="sphere anchor 22°")
    xs = []
    labels = []
    vals = []
    cols = []
    if clump_vals:
        xs.append(0); labels.append("clump\nn=2000 s0"); vals.append(clump_vals[0]); cols.append("tab:blue")
    if len(clump_vals) > 1:
        xs.append(1); labels.append("clump\nn=2000 s1"); vals.append(clump_vals[1]); cols.append("tab:cyan")
    if sphere_vals:
        xs.append(2 if len(clump_vals) > 1 else 1)
        labels.append("sphere\nn=2000 s0"); vals.append(sphere_vals[0]); cols.append("tab:orange")
    ax.bar(xs, vals, color=cols, alpha=0.85, width=0.55)
    for xi, v in zip(xs, vals):
        ax.text(xi, v + 0.4, f"{v:.1f}°", ha="center", fontsize=9)
    ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("repose angle (deg)")
    ax.set_title("Measured repose angles vs registered anchors/band (R2)")
    ax.set_ylim(0, max(40, max(vals + [BAND[1]]) + 4))
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    p = OUT / "fig_comparison.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return str(p)


def fig_convergence(d):
    """Angle vs particle count / seed (convergence + sensitivity)."""
    pts = []
    for r in d["rows"]:
        if r.get("angle_profile_deg") is None:
            continue
        pts.append((r["shape"], r["n_particles"], r["seed"],
                    r["angle_profile_deg"], r.get("quiesced"), r.get("stable")))
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for shape, col, mk in (("clump", "tab:blue", "o"), ("sphere", "tab:orange", "s")):
        sub = [p for p in pts if p[0] == shape]
        if not sub:
            continue
        xs = [f"n={p[1]}\ns{p[2]}" for p in sub]
        ys = [p[3] for p in sub]
        ok = [ (p[4] and p[5]) for p in sub]
        ax.scatter(range(len(sub)), ys, c=col, marker=mk, s=70, zorder=3,
                   label=shape)
        for i, (yy, o) in enumerate(zip(ys, ok)):
            ax.annotate("" if o else " (unstable)", (i, yy),
                        textcoords="offset points", xytext=(0, 8),
                        fontsize=7, color="red" if not o else "0.4")
        ax.set_xticks(range(len(sub)))
        ax.set_xticklabels(xs, fontsize=8)
    ax.axhspan(BAND[0], BAND[1], color="tab:green", alpha=0.15,
               label="clump band 25–35°")
    ax.axhline(REF_CLUMP, color="tab:green", ls="--", lw=1.2)
    ax.axhline(REF_SPHERE, color="tab:orange", ls="--", lw=1.2)
    ax.set_ylabel("repose angle (deg)")
    ax.set_title("Convergence / seed sensitivity (R2)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    p = OUT / "fig_convergence.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return str(p)


def main():
    d = load()
    made = []
    for fn in (fig_pile, fig_comparison, fig_convergence):
        try:
            p = fn(d)
            if p:
                made.append(p)
        except Exception as e:  # noqa: BLE001
            print(f"fig {fn.__name__} failed: {e}", file=sys.stderr)
    print(json.dumps({"figures": made}))


if __name__ == "__main__":
    main()
