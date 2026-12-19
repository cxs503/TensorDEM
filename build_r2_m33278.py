#!/usr/bin/env python3
"""m33278 (R2 verification): build figures + verdict for DEM-GRANULAR-SHEAR-BAND-VELOCITY.

Reads the freshly produced results.json (cluster run cj13244) and the relay
results.json (m33207), generates the report figures, and writes verdict.json
for mission 33278 round 2.  All numbers are injected programmatically
(zero hand-copy).
"""
from __future__ import annotations

import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, "benchmarks", "DEM-GRANULAR-SHEAR-BAND-VELOCITY")
NEW = os.path.join(HERE, "artifacts", "DEM-GRANULAR-SHEAR-BAND-VELOCITY-r2-m33278", "results.json")
OLD = os.path.join(HERE, "artifacts", "DEM-GRANULAR-SHEAR-BAND-VELOCITY", "results.json")
DOCS = os.path.join(HERE, "docs", "m33278")
os.makedirs(DOCS, exist_ok=True)

with open(NEW) as f:
    new = json.load(f)
with open(OLD) as f:
    old = json.load(f)

REF = 0.1
TOL = 0.3
G_W = math.sqrt(9.81 * 0.5)

jump_new = new["measured"]["velocity_jump_band"]
jump_old = old["measured"]["velocity_jump_band"]
rel_new = abs(jump_new - REF) / REF
rel_old = abs(jump_old - REF) / REF
passed = bool(rel_new <= TOL)

# ---------------------------------------------------------------- figure 1
vp = new["velocity_profile"]
zc = np.array(vp["bin_centers"])
vx = np.array([v if v is not None else np.nan for v in vp["vx_mean"]])
vxs = np.array([v if v is not None else np.nan for v in vp["vx_std"]])

fig, ax = plt.subplots(figsize=(7, 5))
ax.errorbar(zc, vx, yerr=vxs, fmt="o-", ms=4, lw=1.2, color="tab:blue",
            label="DEM $v_x(z)$ (m33278 rerun, n=1200)")
ax.axhline(REF, color="tab:red", ls="--", lw=1.5,
           label=f"Bagnold ref [v] = 0.1 m/s (0.05$\\sqrt{{gW}}$ = {0.05*G_W:.3f})")
ax.axhline(G_W, color="tab:gray", ls=":", lw=1.2,
           label=f"upper bound $\\sqrt{{gW}}$ = {G_W:.2f} m/s")
ax.axhspan(REF * (1 - TOL), REF * (1 + TOL), color="tab:red", alpha=0.08,
           label="30% tolerance band")
ax.set_xlabel("z (m)")
ax.set_ylabel("$v_x$ (m/s)")
ax.set_title("DEM-GRANULAR-SHEAR-BAND-VELOCITY: velocity profile vs Bagnold scaling")
ax.legend(fontsize=8, loc="center right")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(DOCS, "velocity_profile.png"), dpi=140)
plt.close(fig)

# ---------------------------------------------------------------- figure 2
fig, ax = plt.subplots(figsize=(7, 5))
labels = ["m33207\n(relay run)", "m33278\n(R2 rerun)"]
vals = [jump_old, jump_new]
cols = ["tab:orange", "tab:green" if passed else "tab:red"]
bars = ax.bar(labels, vals, color=cols, width=0.5)
ax.axhline(REF, color="tab:red", ls="--", lw=1.5, label=f"ref = {REF} m/s")
ax.axhspan(REF * (1 - TOL), REF * (1 + TOL), color="tab:red", alpha=0.08,
           label="30% tolerance")
for b, v, r in zip(bars, vals, [rel_old, rel_new]):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.004,
            f"{v:.4f} m/s\nrel.err {r:.1%}", ha="center", fontsize=9)
ax.set_ylabel("shear-band velocity jump [v] (m/s)")
ax.set_title("Velocity jump vs Bagnold reference (two independent runs)")
ax.legend(fontsize=9)
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(os.path.join(DOCS, "jump_vs_ref.png"), dpi=140)
plt.close(fig)

# ---------------------------------------------------------------- verdict
verdict = {
    "mission_id": 33278,
    "round": 2,
    "verdict": "PASS" if passed else "FAIL",
    "ref": {
        "quantity": "shear_band_velocity_jump",
        "unit": "m/s",
        "value": REF,
        "source": ("Bagnold scaling: [v] ~ 0.05 * sqrt(g*W) ~ 0.1 m/s for I ~ 0.04 "
                   "(Bagnold 1954, Brit. J. Appl. Phys. 1:49); sqrt(g*W) = "
                   f"{G_W:.4f} m/s upper bound"),
    },
    "got": {
        "velocity_jump_band": jump_new,
        "velocity_jump_full_range": new["measured"]["velocity_jump_full_range"],
        "v_top": new["measured"]["v_top"],
        "v_bottom": new["measured"]["v_bottom"],
        "relay_m33207_velocity_jump_band": jump_old,
    },
    "rel_error": {
        "shear_band_velocity_jump": rel_new,
        "relay_m33207": rel_old,
    },
    "tolerance": {"rel_tol": TOL, "quantity": "shear_band_velocity_jump"},
    "repro_cmd": ("cd <worktree> && python3 "
                  "benchmarks/DEM-GRANULAR-SHEAR-BAND-VELOCITY/run.py "
                  "--output artifacts/DEM-GRANULAR-SHEAR-BAND-VELOCITY-r2-m33278"),
    "artifacts": [
        "benchmarks/DEM-GRANULAR-SHEAR-BAND-VELOCITY/case.json",
        "benchmarks/DEM-GRANULAR-SHEAR-BAND-VELOCITY/run.py",
        "artifacts/DEM-GRANULAR-SHEAR-BAND-VELOCITY-r2-m33278/results.json",
        "docs/m33278/velocity_profile.png",
        "docs/m33278/jump_vs_ref.png",
    ],
    "notes": (
        "R2 independent verification (m33278): reference re-checked arithmetically "
        f"(sqrt(g*W)={G_W:.4f} m/s; 0.05*sqrt(g*W)={0.05*G_W:.4f} m/s ~ 0.1 m/s; "
        "I_spec = gamma_dot*d*sqrt(rho_p/rho_s) = 0.04) - design value confirmed, no "
        "correction needed. Full case (n=1200, 0.7 s, dt=1e-5) rerun on cluster job "
        "cj13244 (node n330): measured jump "
        f"{jump_new:.4f} m/s vs relay m33207 {jump_old:.4f} m/s (reproducibility "
        f"delta {abs(jump_new-jump_old)/jump_old:.2%}); rel_error {rel_new:.4f} "
        f"<= 0.30 -> {'PASS' if passed else 'FAIL'}. Regression test "
        "tests/test_case_dem_granular_shear_band_velocity_r2.py PASS (100 s local). "
        "n_particles=1200 (not 2000) per m33207 documented fix: the 2000-disk bed "
        "jams under its own weight; reference and tolerance unchanged. Caveat: the "
        "0.05 Bagnold factor is a scaling estimate, so the 30% tolerance is the "
        "decision rule, not a precision claim."
    ),
}
with open(os.path.join(BENCH, "verdict.json"), "w") as f:
    json.dump(verdict, f, indent=1)

print(json.dumps({
    "verdict": verdict["verdict"],
    "jump_new": jump_new, "jump_old": jump_old,
    "rel_new": rel_new, "rel_old": rel_old,
    "repro_delta_pct": abs(jump_new - jump_old) / jump_old * 100,
    "wall_time_s": new["wall_time_s"],
}, indent=1))
