#!/usr/bin/env python3
"""m30493 R2 audit figures: official (m30448) vs independent rerun (cj8252).

All numbers are injected from the artifact JSONs (zero hand-copy).
"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = "/root/tp-agent/work/m30493/benchmarks/DEM-DIRECT-SHEAR-MU-CALIB"
OFF = os.path.join(BASE, "artifacts")
RUN = os.path.join(BASE, "audit_rerun_m30493", "artifacts")
FIG = os.path.join(BASE, "figures")
os.makedirs(FIG, exist_ok=True)

def load(d, mu, sig):
    return json.load(open(os.path.join(d, f"mu{mu}_sigma{sig}.json")))

mus = [0.3, 0.5, 0.7]
sigs = [2000, 4000, 8000]
ref = 0.38

# ---- Fig 1: ladder mu_macro vs mu_p (official vs rerun), per sigma ----
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
for ax, sig in zip(axes, sigs):
    off_mu = [load(OFF, m, sig)["level"]["mu_macro"] for m in mus]
    run_mu = [load(RUN, m, sig)["level"]["mu_macro"] for m in mus]
    x = np.arange(len(mus))
    ax.bar(x - 0.18, off_mu, 0.36, label="official m30448", color="#4C72B0")
    ax.bar(x + 0.18, run_mu, 0.36, label="rerun cj8252", color="#DD8452")
    ax.axhline(ref, color="k", ls="--", lw=1.2, label=f"ref={ref}")
    ax.axhspan(0.36, 0.40, color="gray", alpha=0.15, label="band 0.36-0.40")
    ax.set_xticks(x); ax.set_xticklabels([f"mu_p={m}" for m in mus])
    ax.set_title(f"sigma_n = {sig} Pa")
    ax.set_ylabel("mu_macro")
    ax.legend(fontsize=8)
fig.suptitle("DEM-DIRECT-SHEAR-MU-CALIB: official vs independent rerun (ladder)")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "m30493_ladder_official_vs_rerun.png"), dpi=110)
plt.close(fig)

# ---- Fig 2: headline mu_p=0.5, mu_macro vs sigma_n (sensitivity) ----
fig, ax = plt.subplots(figsize=(7, 5))
off = [load(OFF, 0.5, s)["level"]["mu_macro"] for s in sigs]
run = [load(RUN, 0.5, s)["level"]["mu_macro"] for s in sigs]
ax.plot(sigs, off, "o-", label="official m30448", color="#4C72B0")
ax.plot(sigs, run, "s--", label="rerun cj8252", color="#DD8452")
ax.axhline(ref, color="k", ls="--", lw=1.2, label=f"ref={ref}")
ax.axhspan(0.36, 0.40, color="gray", alpha=0.15, label="band 0.36-0.40")
ax.set_xlabel("sigma_n (Pa)"); ax.set_ylabel("mu_macro")
ax.set_title("headline mu_p=0.5: mu_macro vs normal stress")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "m30493_headline_mu_vs_sigma.png"), dpi=110)
plt.close(fig)

# ---- Fig 3: bed packing / settle-steps divergence ----
fig, ax = plt.subplots(figsize=(7, 5))
tags = [f"mu{m}_sigma{s}" for m in mus for s in sigs]
off_pack = [load(OFF, m, s)["bed"]["packing_fraction"] for m in mus for s in sigs]
run_pack = [load(RUN, m, s)["bed"]["packing_fraction"] for m in mus for s in sigs]
off_steps = [load(OFF, m, s)["bed"]["steps"] for m in mus for s in sigs]
run_steps = [load(RUN, m, s)["bed"]["steps"] for m in mus for s in sigs]
x = np.arange(len(tags))
ax.scatter(x, off_pack, label="official packing", color="b", s=40)
ax.scatter(x, run_pack, label="rerun packing", color="r", s=40)
ax.set_xticks(x); ax.set_xticklabels(tags, rotation=90, fontsize=7)
ax.set_ylabel("bed packing_fraction")
ax.set_title("bed packing: official vs rerun (settle-step divergence)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "m30493_bed_packing_divergence.png"), dpi=110)
plt.close(fig)

print("figures written to", FIG)
