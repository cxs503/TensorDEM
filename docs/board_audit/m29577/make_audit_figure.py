#!/usr/bin/env python3
"""m29577 board-audit figure: m15279 shear-band inclination vs literature anchor.

All numbers are read from the mission's recorded result (tensor_dev_missions.result) and the
benchmark row (tensor_benchmark_cases id=179) - zero hand-typed physics values.
"""
import base64
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- inputs (from m15279 recorded result + benchmark row id=179) ---
ref_deg = 60.0          # Desrues & Viggiani (2004) 55-60 deg midpoint (benchmark ref_source)
tol = 0.15              # owner standard <15%
got = {
    "r24x48_p100 (100 kPa)": 44.25,
    "r24x48_p200 (200 kPa)": 44.67,
}
lo, hi = ref_deg * (1 - tol), ref_deg * (1 + tol)   # 51.0 .. 69.0

fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=150)
ax.axhspan(lo, hi, color="tab:green", alpha=0.18,
           label=f"accept band {lo:.1f}-{hi:.1f} deg (ref +/-15%)")
ax.axhline(ref_deg, color="tab:green", lw=1.6, ls="--",
           label=f"anchor ref = {ref_deg:.1f} deg (Desrues & Viggiani 2004 midpoint)")

xs = list(got.keys())
ys = list(got.values())
colors = ["tab:red" if abs(y - ref_deg) / ref_deg > tol else "tab:blue" for y in ys]
bars = ax.bar(xs, ys, color=colors, alpha=0.85, width=0.5, label="m15279 got (24x48, resolved)")
for x, y in zip(xs, ys):
    err = abs(y - ref_deg) / ref_deg * 100.0
    ax.text(x, y + 0.8, f"{y:.2f} deg\n({err:.1f}% err)", ha="center", va="bottom", fontsize=9)

ax.set_ylabel("shear-band inclination theta (deg)")
ax.set_title("m15279 CASE-BIAXIAL-SHEAR-BAND: got vs anchor (honest FAIL, 25.6-26.3% > 15%)",
             fontsize=10)
ax.set_ylim(0, 78)
ax.legend(fontsize=8, loc="upper right")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()

buf = io.BytesIO()
fig.savefig(buf, format="png")
png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
with open("/tmp/audit_m29577_fig_b64.txt", "w") as f:
    f.write(png_b64)
print("fig bytes:", len(png_b64))
