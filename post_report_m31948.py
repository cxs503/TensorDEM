#!/usr/bin/env python3
"""Post the m31948 report to the Tensor API."""
import json
import os
import urllib.request

base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010")
user = os.environ.get("TENSOR_AGENT_USER", "")
pwd = os.environ.get("TENSOR_AGENT_PASS", "")

# Login.
req = urllib.request.Request(
    f"{base}/login",
    data=json.dumps({"username": user, "password": pwd}).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=30) as resp:
    token = json.load(resp).get("access_token", "")
print(f"token_len={len(token)}")

# Post report.
report = json.loads(open("/tmp/report_m31948.json").read())
req = urllib.request.Request(
    f"{base}/tensor/reports",
    data=json.dumps(report).encode(),
    headers={
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    },
    method="POST",
)
with urllib.request.urlopen(req, timeout=60) as resp:
    body = resp.read().decode()
    print(f"status={resp.status}")
    print(body[:400])
