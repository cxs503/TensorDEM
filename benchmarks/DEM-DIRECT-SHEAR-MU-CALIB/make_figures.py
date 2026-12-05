#!/usr/bin/env python
"""Generate report figures for DEM-DIRECT-SHEAR-MU-CALIB (m30353).

Reads artifacts/*.json + verdict.json from the benchmark dir and writes
figures/mu_vs_sigma.png (ladder map vs literature anchor) and
figures/headline_tau_sigma.png (Mohr-Coulomb envelope vs anchor band).
All numbers are read from the JSON artifacts (zero hand-copy).
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BENCH = os.path.abspath(os.path.join(os.path.dirname(__file__)))
FIG_DIR = os.path.join(BENCH, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

with open(os.path.join(BENCH, "verdict.json")) as fh:
    verdict = json.load(fh)
with open(os.path.join(BENCH, "case.json")) as fh:
    case = json.load(fh)

ref_mu = verdict["ref"]["mu_macro"]
band = verdict["ref"]["band"]
tol = verdict["tolerance"]["rel_tol"]

recs = []
for path in sorted(glob.glob(os.path.join(BENCH, "artifacts", "mu*.json"))):
    with open(path) as fh:
        recs.append(json.load(fh))

# ---- figure 1: mu_macro map over the (mu_p, sigma_n) ladder ---------------
fig, ax = plt.subplots(figsize=(7.2, 5.0))
mus = sorted({r["case"]["mu_p"] for r in recs})
sigmas = sorted({r["case"]["sigma_target_pa"] for r in recs})
grid = {(r["case"]["mu_p"], r["case"]["sigma_target_pa"]): r for r in recs}
cmap = plt.get_cmap("RdYlGn")
for i, mu in enumerate(mus):
    for j, sg in enumerate(sigmas):
        r = grid[(mu, sg)]
        lv = r["level"]
        muv = lv["mu_macro"]
        if muv != muv:
            continue
        lo, hi = ref_mu * (1 - tol), ref_mu * (1 + tol)
        color = "tab:green" if (lo <= muv <= hi and lv["usable"]) else "tab:red"
        ax.scatter([j], [i], s=1400, color=color, alpha=0.85, zorder=3,
                   edgecolor="k", linewidth=0.8)
        ax.annotate("%.3f" % muv, (j, i), ha="center", va="center",
                    fontsize=9, zorder=4)
        if not lv["usable"]:
            ax.annotate("rejected", (j, i + 0.28), ha="center", fontsize=7,
                        color="tab:red")
ax.set_xticks(range(len(sigmas)))
ax.set_xticklabels(["%g Pa" % s for s in sigmas])
ax.set_yticks(range(len(mus)))
ax.set_yticklabels(["mu_p=%.1f" % m for m in mus])
ax.set_xlabel("normal stress level sigma_n")
ax.set_ylabel("contact friction mu_p")
ax.set_title("DEM-DIRECT-SHEAR-MU-CALIB (m30353): mu_macro over the 3x3 ladder\n"
             "green = within 10%% of anchor %.2f and usable; red = outside" % ref_mu)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "mu_vs_sigma.png"), dpi=100)
plt.close(fig)

# ---- figure 2: tau vs sigma_n per mu_p, anchor band ------------------------
fig, ax = plt.subplots(figsize=(7.2, 5.0))
for mu in mus:
    pts = [r for r in recs if r["case"]["mu_p"] == mu]
    pts.sort(key=lambda r: r["case"]["sigma_target_pa"])
    sg = [r["level"]["sigma_pa"] for r in pts]
    ta = [r["level"]["tau_pa"] for r in pts]
    ax.plot(sg, ta, "o-", label="mu_p=%.1f" % mu)
ax.axhline(0, color="k", linewidth=0.5)
# anchor band: tau = mu * sigma for mu in [band_lo, band_hi]
sg_grid = np.linspace(0, max(s for s in sigmas) * 1.05, 50)
ax.fill_between(sg_grid, band[0] * sg_grid, band[1] * sg_grid,
                color="tab:orange", alpha=0.25,
                label="literature band 0.36-0.40")
ax.plot(sg_grid, ref_mu * sg_grid, "k--", linewidth=1.2,
        label="anchor mu=%.2f" % ref_mu)
ax.set_xlabel("sigma_n (Pa)")
ax.set_ylabel("tau (Pa)")
ax.set_title("Mohr-Coulomb envelope from the DEM ladder vs literature anchor")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "headline_tau_sigma.png"), dpi=100)
plt.close(fig)

# ---- summary table for the report ------------------------------------------
rows = []
for r in recs:
    lv = r["level"]
    rows.append({
        "tag": r["tag"],
        "mu_p": r["case"]["mu_p"],
        "sigma_target_pa": r["case"]["sigma_target_pa"],
        "sigma_pa": round(lv["sigma_pa"], 1),
        "tau_pa": round(lv["tau_pa"], 1),
        "mu_macro": round(lv["mu_macro"], 4) if lv["mu_macro"] == lv["mu_macro"] else None,
        "drift_rel": round(lv["drift_rel"], 4) if lv["drift_rel"] == lv["drift_rel"] else None,
        "usable": lv["usable"],
        "reject": lv["reject_reasons"],
    })
summary = {
    "verdict": verdict["verdict"],
    "headline": {
        "mu_macro": verdict["got"]["mu_macro"],
        "ref": ref_mu,
        "rel_error": verdict["rel_error"],
        "tolerance": tol,
    },
    "bed": {
        "n_particles": verdict["got"]["n_particles"],
        "packing_fraction": verdict["got"]["packing_fraction"],
    },
    "rows": rows,
}
with open(os.path.join(BENCH, "figures", "summary.json"), "w") as fh:
    json.dump(summary, fh, indent=2)
print(json.dumps(summary["headline"], indent=2))
print("figures written to", FIG_DIR)
