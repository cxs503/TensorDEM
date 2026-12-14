#!/usr/bin/env python3
"""Post the m32122 DEM-SEEPAGE-CRITICAL-GRAIENT benchmark report."""
import base64
import json
import sys
from pathlib import Path

import requests

BASE = "http://127.0.0.1:8010/api/v1"
USER = "eco_admin"
PASS = "EcoTest!2026pass"
REPO = Path("/root/tp-agent/work/m32122")

# ---- login ---------------------------------------------------------------- #
tok = ""
for path in ("/auth/login", "/tensor/login"):
    try:
        r = requests.post(BASE + path, json={"username": USER, "password": PASS},
                          timeout=15)
        if r.status_code == 200:
            data = r.json()
            tok = data.get("access_token") or data.get("token") or ""
            if tok:
                print("login via", path, "token len", len(tok))
                break
    except Exception as e:
        print(f"login {path} failed: {e}", file=sys.stderr)
if not tok:
    print("NO TOKEN", file=sys.stderr)
    sys.exit(1)

# ---- payload -------------------------------------------------------------- #
report_md = (REPO / "benchmarks/DEM-SEEPAGE-CRITICAL-GRAIENT/REPORT.md").read_text()
fig_path = REPO / "artifacts/DEM-SEEPAGE-CRITICAL-GRAIENT/fig_seepage_critical_gradient.png"
fig_b64 = base64.b64encode(fig_path.read_bytes()).decode()

report = {
    "title": "DEM-SEEPAGE-CRITICAL-GRAIENT: DEM critical hydraulic gradient vs "
             "Terzaghi i_c=(G_s-1)/(1+e)=1.0 — R1 PASS (rel 6.99%<15%)",
    "summary": ("Benchmark R1: upward seepage through a saturated granular column "
                "(soft-sphere DEM, 600 particles, L-BFGS static equilibrium); "
                "critical gradient = zero of base reaction / heave onset. "
                "VERDICT PASS: i_c,DEM=0.9301 vs Terzaghi spec ref 1.0, "
                "rel_error 6.99%<=15%. Deviation dominated by porosity mismatch "
                "(target 0.394 -> measured 0.4346); self-consistent check vs "
                "measured-porosity Terzaghi 0.29%. Sensitivity n=300/600/1200 + "
                "iter=800 all PASS; C5 mass conservation 0.54%<2% PASS."),
    "scenario_key": "DEM-SEEPAGE-CRITICAL-GRAIENT",
    "mission_id": 32122,
    "tags": ["TensorDEM", "benchmark", "seepage", "piping", "critical-gradient",
             "Terzaghi", "R1", "PASS"],
    "markdown": report_md,
    "figures": [
        {
            "name": "fig_seepage_critical_gradient.png",
            "caption": ("Piping onset: (a) base reaction vs applied gradient — "
                        "DEM points, linear fit, i_c,DEM=0.930 zero crossing, "
                        "Terzaghi ref 1.0; (b) effective-stress profile at i=0 "
                        "(contact plane-cut vs weight integral)."),
            "png_base64": fig_b64,
        }
    ],
}

# ---- post ------------------------------------------------------------------ #
r = requests.post(BASE + "/tensor/reports",
                  headers={"Authorization": f"Bearer {tok}",
                           "Content-Type": "application/json"},
                  json=report, timeout=60)
print("status:", r.status_code)
print("body:", r.text[:600])
sys.exit(0 if r.status_code == 200 else 2)
