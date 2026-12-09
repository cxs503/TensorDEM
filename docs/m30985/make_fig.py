#!/usr/bin/env python3
"""m30985 audit figure: simulation vs rounded-ref (2.87) vs exact Hertz time."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "..", "..", "benchmarks", "DEM-HERTZ-CONTACT-DURATION",
                       "results.json")) as f:
    res = json.load(f)

ref = res["ref"]["hertz_contact_duration_s"]
import math
m = 4.0/3.0*math.pi*0.01**3*7800.0
e_star = 2.0e11/(1.0-0.3**2)
c_exact = 2.0*(2.0/5.0)*math.gamma(2.0/5.0)*math.gamma(0.5)/math.gamma(9.0/10.0)*(15.0/16.0)**0.4
exact = c_exact*(m**2/(e_star**2*0.01*1.0))**0.2  # exact Hertz contact time
scan = res["dt_scan"]

fig, ax = plt.subplots(figsize=(6.4, 4.2))
dts = [s["dt"] for s in scan]
got = [s["contact_duration_s"] for s in scan]
ax.plot(dts, got, "o-", color="tab:blue", lw=1.6, label="Velocity-Verlet sim (this rerun)")
ax.axhline(ref, color="tab:red", ls="--", lw=1.4,
           label=f"case ref (const 2.87): {ref:.4e} s")
ax.axhline(exact, color="tab:green", ls=":", lw=1.6,
           label=f"exact Hertz (const 2.86827): {exact:.4e} s")
ax.axhline(ref * 0.95, color="gray", ls="-.", lw=1.0, label="5% tolerance floor")
ax.set_xscale("log")
ax.set_xlabel("dt (s)")
ax.set_ylabel("contact duration (s)")
ax.set_title("Hertz contact duration: rerun (m30985) vs refs")
ax.legend(fontsize=8)
fig.tight_layout()
out = os.path.join(HERE, "audit_ref_comparison.png")
fig.savefig(out, dpi=150)
print("saved", out)
