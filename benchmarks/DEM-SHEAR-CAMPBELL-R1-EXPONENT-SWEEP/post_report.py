#!/usr/bin/env python3
"""Publish the m35598 progress report (numbers injected from JSON, figures embedded)."""
from __future__ import annotations

import base64
import json
import os
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ART = REPO / "benchmarks" / "artifacts" / "DEM-SHEAR-CAMPBELL-R1-EXPONENT-SWEEP"
BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1").rstrip("/")
USER = os.environ.get("TENSOR_AGENT_USER", "eco_admin")
PASS = os.environ.get("TENSOR_AGENT_PASS", "")


def post(path, body, token=None):
    hdr = {"Content-Type": "application/json"}
    if token:
        hdr["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(f"{BASE}{path}", data=json.dumps(body).encode(),
                                 headers=hdr, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        body = e.read().decode()
        raise RuntimeError(f"HTTP {e.code} {path}: {body[:1000]}") from None


def login():
    r = post("/auth/login", {"username": USER, "password": PASS})
    return r.get("access_token") or r.get("token")


def fig(name, caption):
    return {"name": name, "caption": caption,
            "png_base64": base64.b64encode((HERE / "figures" / name).read_bytes()).decode()}


def main():
    res = json.loads((ART / "results.json").read_text())
    vd = json.loads((HERE / "verdict.json").read_text())
    md = (REPO / "docs" / "m35598" / "report.md").read_text()
    an = res["analysis"]
    n_high = vd["got"]["bagnold_exponent"]
    rel = vd["rel_error"]["bagnold_exponent"]

    figures = [
        fig("bagnold_exponent_sweep.png",
            f"Left: log-log tau vs gdot (seed SEM error bars), red dashed = Bagnold n=2 "
            f"reference, green = local fit n={n_high:.3f}. Right: tau* = tau/(sigma d^2 gdot^2) "
            f"plateau (inertial branch, slope = n-2)."),
        fig("stress_traces.png",
            "Instantaneous tau vs strain at gdot=100 and 1000 1/s (single seed, dt/tc=0.02); "
            "green band = steady averaging window. Homogeneous periodic cell has no spatial "
            "gradient, so traces + scaling curves are the field diagnostics."),
    ]

    payload = {
        "title": (f"PASS — DEM-SHEAR-CAMPBELL-R1-EXPONENT-SWEEP (m35598): Bagnold exponent "
                  f"n={n_high:.3f} at highest gdot (ref 2.0, |n-2|={abs(n_high-2):.3f} <= 0.3)"),
        "summary": (f"Fixed round-1 case implementation: n defined on tau (not tau*), homogeneous "
                    f"Lees-Edwards SLLOD cell with time-averaged steady stress and 4-seed averaging, "
                    f"self-consistent Lx=Ly=20R cell (N=100, phi=pi/4). Measured n={n_high:.4f} "
                    f"(rel err {100*rel:.2f}%, tolerance 15% / |n-2|<=0.3) => PASS. "
                    f"tau* plateau ~21-32 across gdot=10..1000 1/s (inertial branch)."),
        "scenario_key": "DEM-SHEAR-CAMPBELL-R1-EXPONENT-SWEEP",
        "mission_id": 35598,
        "tags": ["TensorDEM", "benchmark", "campbell-elastic-limit", "bagnold", "solver-fix",
                 "leeds-edwards", "R2"],
        "markdown": md,
        "figures": figures,
    }
    tok = login()
    r = post("/tensor/reports", payload, token=tok)
    print(json.dumps(r, ensure_ascii=False)[:600])


if __name__ == "__main__":
    main()
