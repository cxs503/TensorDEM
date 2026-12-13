#!/usr/bin/env python3
"""CASE-DEM-CLUMP-REPOSE: post the R1 paper-grade report to the platform.

Reads ``docs/m31707/REPORT_CASE_DEM_CLUMP_REPOSE.md`` and the figure PNGs
(``artifacts/CASE-DEM-CLUMP-REPOSE/fig_*.png``), builds the report payload and
POSTs it to ``$TENSOR_API_BASE/tensor/reports``.

Run::

    python3 benchmarks/CASE-DEM-CLUMP-REPOSE/post_report.py
"""
from __future__ import annotations

import base64
import json
import os
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
API = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
USER = os.environ.get("TENSOR_AGENT_USER", "eco_admin")
PASS = os.environ.get("TENSOR_AGENT_PASS", "EcoTest!2026pass")


def login() -> str:
    r = requests.post(f"{API}/auth/login",
                      json={"username": USER, "password": PASS}, timeout=30)
    r.raise_for_status()
    return r.json()["access_token"]


def main():
    md = (ROOT / "docs/m31707/REPORT_CASE_DEM_CLUMP_REPOSE.md").read_text()
    art = ROOT / "artifacts/CASE-DEM-CLUMP-REPOSE"
    figures = []
    for name in ("fig_pile_profile.png", "fig_angle_vs_band.png"):
        p = art / name
        if p.exists():
            figures.append({
                "name": name,
                "caption": ("settled dumbbell pile (|x|, z) profile + fitted slope"
                            if "pile" in name else
                            "measured repose angle vs literature band + rel-tol window"),
                "png_base64": base64.b64encode(p.read_bytes()).decode(),
            })
    payload = {
        "title": "CASE-DEM-CLUMP-REPOSE (R1): dumbbell clump repose angle vs "
                 "literature band -- benchmark validation",
        "summary": "Gravity-deposition pour of 5000 two-sphere dumbbell clumps "
                   "(R=1mm, rho=2500) onto a rough plane (mu=0.5, mu_r=0.3); "
                   "settled pile repose angle measured and compared against the "
                   "literature band (clump 25-35 deg / ref 30 deg; sphere ~22 deg).",
        "scenario_key": "bench-dem-clump-repose-verify-r1",
        "mission_id": 31707,
        "tags": ["TensorDEM", "clump", "repose-angle", "benchmark", "R1"],
        "markdown": md,
        "figures": figures,
    }
    token = login()
    r = requests.post(f"{API}/tensor/reports",
                      headers={"Authorization": f"Bearer {token}"},
                      json=payload, timeout=60)
    print("status", r.status_code)
    print(r.text[:500])


if __name__ == "__main__":
    main()
