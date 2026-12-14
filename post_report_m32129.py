#!/usr/bin/env python3
"""Post the m32129 DEM-SEEPAGE-CRITICAL-GRAIENT independent-audit report."""
import base64
import json
import sys
from pathlib import Path

import requests

BASE = "http://127.0.0.1:8010/api/v1"
USER = "eco_admin"
PASS = "EcoTest!2026pass"
REPO = Path("/root/tp-agent/work/m32129")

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
report_md = (REPO / "benchmarks/DEM-SEEPAGE-CRITICAL-GRAIENT/AUDIT_REPORT.md").read_text()
fig_path = REPO / "artifacts/DEM-SEEPAGE-CRITICAL-GRAIENT/fig_seepage_critical_gradient.png"
fig_b64 = base64.b64encode(fig_path.read_bytes()).decode()

report = {
    "title": "DEM-SEEPAGE-CRITICAL-GRAIENT 独立复核 R1: PASS — 重跑逐位复现 m32122 "
             "(i_c,DEM=0.9301 vs Terzaghi 1.0, rel 6.99%<15%), 参考值四路核实, 无造假",
    "summary": ("Independent audit of m32122 PASS: re-ran repro_cmd on merged "
                "worktree (git ab281749, same seed/config), i_c,DEM=0.9301 vs "
                "Terzaghi 1.0, rel 6.99%<=15% — bit-for-bit identical to m32122. "
                "Ref verified 4 ways (algebraic identity, repo function 0.9999, "
                "docs, test). Tamper check: 8 new files only, no src/tests/ref/ "
                "tolerance changes, no hardcoded got. Sensitivity all PASS "
                "(9.29/6.99/5.05/6.84%). C5 0.54%<2% PASS. Verdict: PASS."),
    "scenario_key": "DEM-SEEPAGE-CRITICAL-GRAIENT",
    "mission_id": 32129,
    "tags": ["TensorDEM", "benchmark", "seepage", "piping", "critical-gradient",
             "Terzaghi", "R1", "independent-audit", "PASS"],
    "markdown": report_md,
    "figures": [
        {
            "name": "fig_seepage_critical_gradient.png",
            "caption": ("Piping onset (independent re-run): (a) base reaction vs "
                        "applied gradient — DEM points, linear fit, "
                        "i_c,DEM=0.930 zero crossing, Terzaghi ref 1.0; "
                        "(b) effective-stress profile at i=0 (contact plane-cut "
                        "vs weight integral)."),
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
