#!/usr/bin/env python3
"""Post the m31369 DEM-PLANE-SHEAR-MUI-FIT benchmark report."""
import base64
import json
import sys
from pathlib import Path

import requests

API_BASE = "http://127.0.0.1:8010/api/v1"
USER = "eco_admin"
PASS = "EcoTest!2026pass"
REPO = Path("/root/tp-agent/work/m31369")

# Login
login_resp = requests.post(f"{API_BASE}/auth/login",
                           json={"username": USER, "password": PASS})
token = login_resp.json().get("access_token")
if not token:
    print("Login failed:", login_resp.text)
    sys.exit(1)
print("token ok")

report_md = (REPO / "benchmarks/DEM-PLANE-SHEAR-MUI-FIT/REPORT.md").read_text()
fig_path = REPO / "benchmarks/DEM-PLANE-SHEAR-MUI-FIT/fig_mu_i_fit.png"
fig_b64 = base64.b64encode(fig_path.read_bytes()).decode()

report = {
    "title": "DEM-PLANE-SHEAR-MUI-FIT: 2-D disk mu(I) linear-law fit vs da Cruz 2005 — R1 FAIL",
    "summary": ("Benchmark R1: fit mu=mu_min+b*I to measured (I_bulk,mu_bulk) of a "
                "2-D disk plane-shear cell (800 disks, P=1000 Pa) and compare to "
                "da Cruz 2005 (0.22, 1.0). VERDICT FAIL: fitted b=0.559 vs 1.0 "
                "(44.1%>10%); servo holds only 125-721 Pa (not 1000 Pa), so only "
                "2/4 points fall in the linear regime (I_bulk<0.2)."),
    "scenario_key": "DEM-PLANE-SHEAR-MUI-FIT",
    "mission_id": 31369,
    "tags": ["TensorDEM", "benchmark", "mu(I)", "plane-shear", "R1", "FAIL"],
    "markdown": report_md,
    "figures": [
        {
            "name": "fig_mu_i_fit.png",
            "caption": ("Measured (I_bulk, mu_bulk) points (blue), da Cruz 2005 "
                        "linear law mu=0.22+1.0*I (black dashed), and the fitted "
                        "line mu=0.1425+0.5586*I (red). Only 2/4 points lie in the "
                        "linear regime I<0.2; the fitted slope is 44% below the "
                        "reference."),
            "png_base64": fig_b64,
        }
    ],
}

headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
resp = requests.post(f"{API_BASE}/tensor/reports", json=report, headers=headers)
print("Report posted:", resp.status_code)
print(resp.text[:300])
