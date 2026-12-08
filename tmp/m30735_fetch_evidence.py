#!/usr/bin/env python3
"""Fetch prior evidence reports (#28923/#29027 1D wave chain FAIL->R2) for context."""
import json
import os
import urllib.request

BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
USER = os.environ["TENSOR_AGENT_USER"]
PASS = os.environ["TENSOR_AGENT_PASS"]


def post(path, payload):
    req = urllib.request.Request(
        BASE + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.load(r)


def get(path, token):
    req = urllib.request.Request(BASE + path, headers={"Authorization": "Bearer " + token})
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.load(r)


tok = post("/auth/login", {"username": USER, "password": PASS})["access_token"]
with open("/tmp/tok.txt", "w") as fh:
    fh.write(tok)

for rid in (28923, 29027):
    try:
        data = get(f"/tensor/reports/{rid}", tok)
        rep = data.get("report", data)
        print("=" * 70)
        print("REPORT", rid, "title:", rep.get("title"))
        print("summary:", (rep.get("summary") or "")[:800])
        md = rep.get("markdown") or ""
        print("markdown_len:", len(md))
        print(md[:3000])
    except Exception as exc:  # noqa: BLE001
        print("REPORT", rid, "FETCH FAIL:", exc)
