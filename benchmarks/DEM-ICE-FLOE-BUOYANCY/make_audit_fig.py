"""Independent-review R1 figure: DEM-ICE-FLOE-BUOYANCY settle relaxation + ref-vs-got.

Reads only from benchmarks/DEM-ICE-FLOE-BUOYANCY/artifacts/results.json (zero hand-copy).
"""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "DEM-ICE-FLOE-BUOYANCY", "artifacts", "results.json")
OUT = os.path.join(HERE, "..", "DEM-ICE-FLOE-BUOYANCY", "artifacts", "audit_fig.png")

d = json.load(open(RES))
p = d["full_case_trees"]["primary"]
hist = p["history"]
t = [h["t"] for h in hist]
s = [h["submerged_fraction"] for h in hist]
z = [h["z"] for h in hist]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

# left: submerged-fraction relaxation vs Archimedes line
ax = axes[0]
ax.plot(t, s, "-", color="#1f77b4", lw=1.6, label="simulated submerged fraction")
ax.axhline(p["ref"]["submerged_fraction_archimedes"], color="#d62728", ls="--", lw=1.4,
           label="Archimedes $\\rho_i/\\rho_w$ = 0.9")
ax.axhline(0.5, color="#7f7f7f", ls=":", lw=1.0, label="initial 50% (waterline)")
ax.set_xlabel("time [s]")
ax.set_ylabel("submerged volume fraction")
ax.set_title("Floe settle relaxation (primary, dt=5e-4)")
ax.legend(loc="lower right", fontsize=8)
ax.set_ylim(0.45, 0.95)
ax.grid(alpha=0.3)

# right: ref vs got for the two spec quantities
ax = axes[1]
q = ["freeboard_fraction", "draft_fraction"]
ref = [d["ref"]["freeboard_fraction"], d["ref"]["draft_fraction"]]
got = [d["primary"]["got"]["freeboard_fraction"], d["primary"]["got"]["draft_fraction"]]
x = [0, 1]
w = 0.32
b1 = ax.bar([i - w / 2 for i in x], ref, w, color="#2ca02c", label="ref (Archimedes)")
b2 = ax.bar([i + w / 2 for i in x], got, w, color="#1f77b4", label="got (simulation)")
for i, (r, g) in enumerate(zip(ref, got)):
    ax.text(i - w / 2, r + 0.01, f"{r:.4f}", ha="center", fontsize=9)
    ax.text(i + w / 2, g + 0.01, f"{g:.4f}", ha="center", fontsize=9)
    err = abs(g - r) / r
    ax.text(i, -0.06, f"rel_err {err:.2e}", ha="center", fontsize=9, color="#d62728")
ax.set_xticks(x)
ax.set_xticklabels(q)
ax.set_ylim(0, 1.05)
ax.set_ylabel("fraction")
ax.set_title("Spec quantities: ref vs got (rel_tol=0.05)")
ax.legend(loc="upper left", fontsize=8)
ax.grid(alpha=0.3, axis="y")

fig.tight_layout()
fig.savefig(OUT, dpi=130)
print("wrote", OUT, os.path.getsize(OUT), "bytes")
