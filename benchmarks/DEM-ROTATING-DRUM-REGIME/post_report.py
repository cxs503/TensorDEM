#!/usr/bin/env python3
"""m35188: post the paper-grade report to the platform (login + POST /tensor/reports)."""
from __future__ import annotations

import json
import os
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
API = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
USER = os.environ.get("TENSOR_AGENT_USER", "eco_admin")
PASS = os.environ.get("TENSOR_AGENT_PASS", "EcoTest!2026pass")


def main() -> None:
    report = json.load(open(os.path.join(HERE, "report_m35188.json")))
    req = urllib.request.Request(
        API + "/auth/login",
        data=json.dumps({"username": USER, "password": PASS}).encode(),
        method="POST")
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=30) as r:
        tok = json.loads(r.read().decode())["access_token"]

    req = urllib.request.Request(
        API + "/tensor/reports",
        data=json.dumps(report).encode(),
        method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", "Bearer " + tok)
    with urllib.request.urlopen(req, timeout=60) as r:
        body = r.read().decode()
        print("POST /tensor/reports ->", r.status, body[:300])


if __name__ == "__main__":
    main()
