#!/usr/bin/env python3
"""Login + post the m29646 report (reads creds from env, never echoes them)."""
import json
import os
import urllib.request

base = os.environ["TENSOR_API_BASE"].rstrip("/")
user = os.environ["TENSOR_AGENT_USER"]
pw = os.environ["TENSOR_AGENT_PASS"]

def post(path, payload, token=None):
    req = urllib.request.Request(base + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    if token:
        req.add_header("Authorization", "Bearer " + token)
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.status, r.read().decode()

# login endpoint is /login (per openapi.json), not /tensor/login
st, body = post("/login", {"username": user, "password": pw})
tok = json.loads(body).get("token", "") or json.loads(body).get("access_token", "")
print("login status", st, "token_len", len(tok))
if not tok:
    print("login body:", body[:300])
    raise SystemExit("login failed")

# reports endpoint is /reports (per openapi.json), not /tensor/reports
st, body = post("/reports", json.load(open("/tmp/report_m29646.json")), tok)
print("report status", st)
print(body[:500])
