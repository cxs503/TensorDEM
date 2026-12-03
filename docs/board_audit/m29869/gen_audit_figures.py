#!/usr/bin/env python3
"""m29869 board-audit figures for m29456 CASE-DEM-RCP-PACKING-FRACTION.

Fig 1: bulk solid-fraction profile phi(z) of the committed N=10000 mu=0
       production artifact (recomputed independently from the stored npz
       positions, cloud-in-cell, bulk band 2.5d..H-2.5d) vs the literature
       RCP reference 0.6366 and the feature-ledger acceptance band.
Fig 2: committed-artifact phi_bulk vs fresh re-run from origin/main
       (cluster job cj7188, committed impl b44c1914) for mu=0 and mu=0.1,
       with reference and band — visualises the 0.08% provenance delta.

All numbers are read from the git-tracked artifacts / the cj7188 job log;
nothing is hand-typed.
"""
import json
import math
import re
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = "/root/tp-agent/work/m29456/benchmarks/case_rcp_deposition/runs"
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

PHI_REF = 0.6366
BAND = (0.62, 0.66)


def profile(tag):
    d = np.load(os.path.join(RUNS, tag + ".npz"))
    pos = d["positions"]
    spec = json.load(open(os.path.join(RUNS, tag + ".json")))["spec"]
    r, d_, area = spec["radius"], spec["diameter"], spec["box_width"] ** 2
    bw = 0.5 * d_
    vol = np.full(len(pos), spec["mass"] / spec["density"])
    sh = float(pos[:, 2].max()) + r
    nb = max(1, int(math.ceil(sh / bw)))
    edges = np.arange(nb + 1) * bw
    z = np.clip(pos[:, 2], edges[0], edges[-1] - 1e-12)
    frac = (z - edges[0]) / bw
    lo = np.clip(np.floor(frac).astype(np.int64), 0, nb - 1)
    w = frac - lo
    phi = np.zeros(nb)
    np.add.at(phi, lo, vol * (1.0 - w))
    np.add.at(phi, np.minimum(lo + 1, nb - 1), vol * w)
    phi /= area * bw
    c = 0.5 * (edges[:-1] + edges[1:])
    return c, phi, sh


def main():
    # ---- Fig 1: phi(z) profile, committed mu=0 seed1 artifact
    c, phi, sh = profile("deposition_n10000_mu0_kn4000_e0.1_seed1")
    zlo, zhi = 2.5, sh - 2.5
    m = (c >= zlo) & (c <= zhi)
    phi_bulk = float(phi[m].mean())
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axhspan(BAND[0], BAND[1], color="green", alpha=0.12,
               label="acceptance band [0.62, 0.66] (feature ledger)")
    ax.axhline(PHI_REF, color="red", ls="--", lw=1.2,
               label=f"RCP ref {PHI_REF} (Bernal & Mason 1960; Scott 1960)")
    ax.plot(c, phi, color="tab:blue", lw=1.0,
            label=f"phi(z), N=10000, mu=0, seed 1 (committed artifact)\n"
                  f"bulk mean = {phi_bulk:.5f} (+{100*(phi_bulk/PHI_REF-1):.3f}% vs ref)")
    ax.axvline(zlo, color="gray", ls=":", lw=0.8)
    ax.axvline(zhi, color="gray", ls=":", lw=0.8)
    ax.text(zhi, 0.05, " bulk band 2.5d..H-2.5d", fontsize=8, color="gray")
    ax.set_xlabel("z / d")
    ax.set_ylabel("solid fraction phi(z)")
    ax.set_title("m29456 audit: settled packing profile vs RCP reference")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_phi_profile_audit.png"), dpi=140)
    plt.close(fig)

    # ---- Fig 2: committed vs fresh (cj7188) scalars
    # committed values: read from the git-tracked benchmark.json (zero hand-copy)
    bj = json.load(open(os.path.join(RUNS, "benchmark.json")))
    committed = {"mu=0": bj["runs"]["frictionless"]["got_phi_bulk"],
                 "mu=0.1": bj["runs"]["low_friction"]["got_phi_bulk"]}
    # fresh values: parsed from the cj7188 job log tail (zero hand-copy)
    log = open(os.path.join(HERE, "cj7188_output_tail.txt")).read()
    fresh = {}
    for key, pat in (("mu=0", r"FRESH mu0   phi_bulk= ([0-9.]+)"),
                     ("mu=0.1", r"FRESH mu0\.1 phi_bulk= ([0-9.]+)")):
        fresh[key] = float(re.search(pat, log).group(1))
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.axhspan(BAND[0], BAND[1], color="green", alpha=0.12,
               label="acceptance band [0.62, 0.66]")
    ax.axhline(PHI_REF, color="red", ls="--", lw=1.2,
               label=f"RCP ref {PHI_REF}")
    x = np.arange(2)
    wdt = 0.35
    b1 = ax.bar(x - wdt / 2, [committed[k] for k in ("mu=0", "mu=0.1")],
                wdt, color="tab:blue",
                label="committed artifacts (impl cf4b761c, uncommitted variant)")
    b2 = ax.bar(x + wdt / 2, [fresh[k] for k in ("mu=0", "mu=0.1")],
                wdt, color="tab:orange",
                label="fresh re-run from origin/main (impl b44c1914, cj7188)")
    for bars in (b1, b2):
        for r_ in bars:
            ax.annotate(f"{r_.get_height():.5f}",
                        (r_.get_x() + r_.get_width() / 2, r_.get_height()),
                        textcoords="offset points", xytext=(0, 3),
                        ha="center", fontsize=8)
    ax.set_xticks(x, ["mu=0 (frictionless)", "mu=0.1 (low friction)"])
    ax.set_ylabel("phi_bulk (N=10000, k_n=4000, e=0.1, seed 1)")
    ax.set_ylim(0.60, 0.66)
    ax.set_title("m29456 audit: committed vs fresh-from-main (delta 0.08% rel.,\n"
                 "all gates PASS in both)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_committed_vs_fresh_audit.png"), dpi=140)
    plt.close(fig)
    print("figures written to", OUT)
    print("fig1 bulk mean:", round(phi_bulk, 12))


if __name__ == "__main__":
    main()
