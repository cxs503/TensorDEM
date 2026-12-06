#!/usr/bin/env python
"""Figures for DEM-DIRECT-SHEAR-MU-CALIB (m30408, solver/case correction round).

All numbers are read from the machine-written JSON artifacts (no hand copy):
  * docs/m30408/ablation/probe_ab_*.json      -- ablation (one point per model variant)
  * docs/m30408/ablation/probe_hist_*.json    -- traction history of the ablation
  * docs/m30408/profile/probe_profile_*.json  -- velocity profile (shear band)
  * benchmarks/DEM-DIRECT-SHEAR-MU-CALIB/artifacts/*.json -- the final 3x3 ladder
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BENCH = os.path.join(REPO, "benchmarks", "DEM-DIRECT-SHEAR-MU-CALIB")
FIG_DIR = os.path.join(BENCH, "figures")
ABL = os.path.join(REPO, "docs", "m30408", "ablation")
PROF = os.path.join(REPO, "docs", "m30408", "profile")
os.makedirs(FIG_DIR, exist_ok=True)

with open(os.path.join(BENCH, "case.json")) as fh:
    case = json.load(fh)
with open(os.path.join(BENCH, "verdict.json")) as fh:
    verdict = json.load(fh)

ref_mu = float(verdict["ref"]["mu_macro"])
band = verdict["ref"]["band"]
tol = float(verdict["tolerance"]["rel_tol"])
sigma_ref = 4000.0
summary = {"ref_mu_macro": ref_mu, "band": band, "tol": tol, "figures": []}


def load_ablation():
    out = {}
    for path in sorted(glob.glob(os.path.join(ABL, "probe_ab_*.json"))):
        with open(path) as fh:
            rec = json.load(fh)
        out[rec["variant"]] = rec
    return out


def load_hist(variant):
    path = os.path.join(ABL, "probe_hist_%s_g040_s6107.json" % variant)
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# figure 1: traction history tau(gamma) of the ablation variants
# ---------------------------------------------------------------------------
abl = load_ablation()
order = [v for v in ("v0_baseline", "v1_block", "v2_dash", "v5_dashnorm",
                     "v6_dashnorm_spin", "v4_spinfix") if v in abl]
labels = {
    "v0_baseline": "v0 legacy model (no shear dashpot, point sampling)",
    "v1_block": "v1 + block (anti-aliased) sampling",
    "v2_dash": "v2 + Cundall-Strack shear dashpot",
    "v4_spinfix": "v4 + wall spin kinematics",
    "v5_dashnorm": "v5 dashpot with zeta_n = 0.3579",
    "v6_dashnorm_spin": "v6 dashpot(zeta_n) + wall spin kinematics",
}
fig, ax = plt.subplots(figsize=(8.4, 4.8))
for v in order:
    h = load_hist(v)
    if h is None:
        continue
    g = np.asarray(h["disp"], dtype=float)
    tau = np.asarray(h["tau"], dtype=float)
    k = 9                                    # smooth for readability
    ker = np.ones(k) / k
    tau_s = np.convolve(tau, ker, mode="same")
    ax.plot(g, tau_s, lw=1.2, label=labels.get(v, v))
ax.axhspan(band[0] * sigma_ref, band[1] * sigma_ref, color="0.85", zorder=0,
            label="literature band 0.36-0.40 x sigma_n = %.0f Pa" % sigma_ref)
ax.axhline(ref_mu * sigma_ref, color="k", ls="--", lw=1.0,
           label="anchor mu_macro = %.2f (%.0f Pa)" % (ref_mu, ref_mu * sigma_ref))
ax.set_xlabel("engineering shear strain  gamma  [-]")
ax.set_ylabel("platen shear traction  tau  [Pa]")
ax.set_title("Direct-shear traction history, mu_p = 0.5, sigma_n = 4000 Pa (m30408 ablation)")
ax.legend(fontsize=7.5, loc="lower right")
ax.grid(alpha=0.3)
fig.tight_layout()
p1 = os.path.join(FIG_DIR, "m30408_tau_gamma_ablation.png")
fig.savefig(p1, dpi=120)
plt.close(fig)
summary["figures"].append(os.path.basename(p1))

# ---------------------------------------------------------------------------
# figure 2: stationarity (drift_rel) per variant + the measured mu_macro
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
vs = [v for v in order if v in abl]
drifts = [abl[v]["drift_rel"] for v in vs]
mus = [abl[v]["mu_macro"] for v in vs]
axes[0].bar(range(len(vs)), drifts, color=["tab:red" if abs(d) > tol else "tab:green"
                                           for d in drifts])
axes[0].axhline(tol, color="k", ls="--", lw=1.0)
axes[0].axhline(-tol, color="k", ls="--", lw=1.0)
axes[0].set_xticks(range(len(vs)))
axes[0].set_xticklabels([v.replace("_", "\n") for v in vs], fontsize=7)
axes[0].set_ylabel("drift_rel over the measured window [-]")
axes[0].set_title("G2 stationarity (|drift| <= %.2f)" % tol)
axes[0].grid(alpha=0.3, axis="y")
axes[1].bar(range(len(vs)), mus, color="tab:blue")
axes[1].axhspan(band[0], band[1], color="0.85", zorder=0)
axes[1].axhline(ref_mu, color="k", ls="--", lw=1.0)
axes[1].set_xticks(range(len(vs)))
axes[1].set_xticklabels([v.replace("_", "\n") for v in vs], fontsize=7)
axes[1].set_ylabel("mu_macro  [-]")
axes[1].set_title("macroscopic friction vs anchor %.2f" % ref_mu)
axes[1].grid(alpha=0.3, axis="y")
fig.tight_layout()
p2 = os.path.join(FIG_DIR, "m30408_ablation_stationarity.png")
fig.savefig(p2, dpi=120)
plt.close(fig)
summary["figures"].append(os.path.basename(p2))

# ---------------------------------------------------------------------------
# figure 3: the final 3x3 ladder
# ---------------------------------------------------------------------------
recs = []
for path in sorted(glob.glob(os.path.join(BENCH, "artifacts", "mu*.json"))):
    with open(path) as fh:
        recs.append(json.load(fh))
if recs:
    mus_l = sorted({r["case"]["mu_p"] for r in recs})
    sig_l = sorted({r["case"]["sigma_target_pa"] for r in recs})
    grid = {(r["case"]["mu_p"], r["case"]["sigma_target_pa"]): r for r in recs}
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for i, mu_p in enumerate(mus_l):
        xs, ys, cs = [], [], []
        for j, sg in enumerate(sig_l):
            r = grid.get((mu_p, sg))
            if r is None:
                continue
            lv = r["level"]
            xs.append(j)
            ys.append(lv["mu_macro"])
            ok = lv["usable"] and abs(lv["mu_macro"] / ref_mu - 1.0) <= tol
            cs.append("tab:green" if ok else "tab:red")
            ax.annotate("%.3f%s" % (lv["mu_macro"], "" if ok else "\n(rejected)"),
                        (j, i), ha="center", va="center", fontsize=8)
        ax.scatter(xs, [i] * len(xs), s=1200, c=cs, alpha=0.85, zorder=3,
                   edgecolor="k", linewidth=0.8)
    ax.axhspan(band[0], band[1], color="0.85", zorder=0,
               label="literature band 0.36-0.40")
    ax.axhline(ref_mu, color="k", ls="--", lw=1.0, label="anchor 0.38")
    ax.set_xticks(range(len(sig_l)))
    ax.set_xticklabels(["%g Pa" % s for s in sig_l])
    ax.set_yticks(range(len(mus_l)))
    ax.set_yticklabels(["mu_p = %.1f" % m for m in mus_l])
    ax.set_xlabel("normal stress level  sigma_n  [Pa]")
    ax.set_ylabel("particle friction coefficient")
    ax.set_title("DEM-DIRECT-SHEAR-MU-CALIB ladder (m30408, corrected model)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p3 = os.path.join(FIG_DIR, "m30408_ladder.png")
    fig.savefig(p3, dpi=120)
    plt.close(fig)
    summary["figures"].append(os.path.basename(p3))

# ---------------------------------------------------------------------------
# figure 4: velocity profile (where the shear band sits)
# ---------------------------------------------------------------------------
prof_files = sorted(glob.glob(os.path.join(PROF, "probe_profile_*.json")))
if prof_files:
    with open(prof_files[-1]) as fh:
        pr = json.load(fh)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    profiles = pr["profiles"]
    step = max(len(profiles) // 6, 1)
    for p in profiles[::step]:
        ax.plot(p["vx_mean"], p["z_centers"], "o-", ms=2.5, lw=1.0,
                label="gamma = %.2f" % p["gamma"])
    ax.set_xlabel("mean horizontal velocity  v_x  [m/s]")
    ax.set_ylabel("height  z  [m]")
    ax.set_title("velocity profile of the sheared bed (%s, gamma = %.2f)"
                 % (pr["variant"], pr["gamma"]))
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p4 = os.path.join(FIG_DIR, "m30408_velocity_profile.png")
    fig.savefig(p4, dpi=110)
    plt.close(fig)
    summary["figures"].append(os.path.basename(p4))

with open(os.path.join(FIG_DIR, "m30408_summary.json"), "w") as fh:
    json.dump(summary, fh, indent=2)
print(json.dumps(summary, indent=1))