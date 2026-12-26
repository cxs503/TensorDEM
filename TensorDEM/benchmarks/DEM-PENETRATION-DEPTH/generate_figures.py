"""Generate benchmark figures from results.json (zero hand-transcription)."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
res = json.load(open(os.path.join(HERE, "..", "..", "artifacts", "DEM-PENETRATION-DEPTH", "results.json")))
pv = res["per_velocity"]
v0 = np.array([p["v0"] for p in pv])
hd = np.array([p["penetration_depth_d"] for p in pv])
sc = res["scaling"]
alpha = sc["alpha"]

fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
# left: h/d vs v0
ax[0].plot(v0, hd, "o-", color="tab:blue", label="DEM (this work)")
vr = np.linspace(0.3, 3.2, 100)
ax[0].plot(vr, 8.0 * (vr / 1.0) ** 2.0, "k--", lw=1, label="Warren 2002: h/d=8 @ v0=1, h~v0$^2$")
ax[0].set_xlabel("impact velocity $v_0$ (m/s)")
ax[0].set_ylabel("penetration depth $h/d$")
ax[0].set_title("Penetration depth vs impact velocity")
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3)
# right: log-log fit
m = (v0 > 0) & (hd > 0)
ax[1].loglog(v0[m], hd[m], "o-", color="tab:blue", label="DEM data")
ax[1].loglog(vr, np.exp(sc.get("beta", np.log(hd[m].mean()))) * vr ** alpha, "r--",
             lw=1, label=f"fit $h\\propto v_0^{{\\alpha}}$, $\\alpha$={alpha:.2f}")
ax[1].set_xlabel("$v_0$ (m/s)")
ax[1].set_ylabel("$h/d$")
ax[1].set_title(f"Log-log scaling ($\\alpha$={alpha:.2f}, ref 2.0)")
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3, which="both")
fig.tight_layout()
out = os.path.join(HERE, "figures", "benchmark_results.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=110)
print("saved", out)
