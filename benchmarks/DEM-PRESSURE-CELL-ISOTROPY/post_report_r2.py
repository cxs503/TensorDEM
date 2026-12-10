#!/usr/bin/env python
"""Post the R2 report for DEM-PRESSURE-CELL-ISOTROPY (m31241)."""
import json
import os
import requests

BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
USER = os.environ.get("TENSOR_AGENT_USER", "eco_admin")
PASS = os.environ.get("TENSOR_AGENT_PASS", "EcoTest!2026pass")

# login
r = requests.post(f"{BASE}/login", json={"username": USER, "password": PASS})
r.raise_for_status()
token = r.json()["access_token"]
print("login:", r.status_code, "token len:", len(token) if token else None)

here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "report_payload_r2.json")) as fh:
    payload = json.load(fh)

report = {
    "title": payload["title"],
    "summary": ("R2 honest-FAIL: the as-registered DEM-PRESSURE-CELL-ISOTROPY "
                "geometry (0.10 m box, N=1000) yields a degenerate bulk-stress "
                "measurement — box 99.6% empty, K=-1.4e5 unphysical, "
                "anisotropy=0 exact by x<->y-symmetric construction. The "
                "SpherePack engine is exonerated by a filled-box control "
                "(L=0.02 m: K=1.05, A=-0.0315, 52% solid). Reference and "
                "tolerance unchanged; next step = fill the box / non-symmetric "
                "perturbation."),
    "scenario_key": payload["scenario_key"],
    "mission_id": payload["mission_id"],
    "tags": payload["tags"],
    "markdown": payload["markdown"],
    "figures": payload["figures"],
}

r = requests.post(f"{BASE}/tensor/reports",
                  headers={"Authorization": f"Bearer {token}"},
                  json=report)
print("report POST:", r.status_code)
print(r.text[:500])
