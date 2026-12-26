#!/usr/bin/env python3
"""Login + POST the m35450 report via urllib (curl is legacy-banned)."""
import json
import os
import urllib.request

base = os.environ["TENSOR_API_BASE"].rstrip("/")
user = os.environ["TENSOR_AGENT_USER"]
pw = os.environ["TENSOR_AGENT_PASS"]


def post(path, payload, token=None):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(base + path, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", "Bearer " + token)
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.status, r.read().decode()


# login
st, body = post("/login", {"username": user, "password": pw})
print("login status", st)
tok = json.loads(body).get("access_token") or json.loads(body).get("token", "")
print("token_len", len(tok))
if not tok:
    print("LOGIN BODY:", body[:300])
    raise SystemExit(1)

# post report
report = json.load(open("/tmp/report.json"))
st, body = post("/tensor/reports", report, token=tok)
print("report status", st)
print("report resp:", body[:400])
