#!/usr/bin/env python3
"""Login and post the m34638 report."""
import json
import os
import urllib.request

base = os.environ["TENSOR_API_BASE"]
user = os.environ["TENSOR_AGENT_USER"]
pw = os.environ["TENSOR_AGENT_PASS"]

req = urllib.request.Request(
    base + "/auth/login",
    data=json.dumps({"username": user, "password": pw}).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=30) as r:
    token = json.load(r).get("access_token", "")
print("token_len:", len(token))

report = json.load(open("/tmp/report_m34638.json"))
req = urllib.request.Request(
    base + "/tensor/reports",
    data=json.dumps(report).encode(),
    headers={
        "Authorization": "Bearer " + token,
        "Content-Type": "application/json",
    },
    method="POST",
)
try:
    with urllib.request.urlopen(req, timeout=60) as r:
        body = r.read().decode()
        print("status:", r.status)
        print(body[:500])
except urllib.error.HTTPError as e:
    print("HTTP error:", e.code)
    print(e.read().decode()[:500])
