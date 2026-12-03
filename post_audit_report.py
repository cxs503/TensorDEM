#!/usr/bin/env python3
"""Post the m29672 audit report to /tensor/reports (canonical endpoint)."""
import json, os, urllib.request

base = os.environ["TENSOR_API_BASE"].rstrip("/")
def req(method, path, payload=None, token=None):
    headers = {"Content-Type": "application/json"}
    if token: headers["Authorization"] = "Bearer " + token
    data = json.dumps(payload).encode() if payload is not None else None
    r = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(r, timeout=120) as resp:
            return resp.status, resp.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:400]

st, body = req("POST", "/login", {"username": os.environ["TENSOR_AGENT_USER"], "password": os.environ["TENSOR_AGENT_PASS"]})
tok = json.loads(body).get("access_token", "") or json.loads(body).get("token", "")
print("login", st, "token_len", len(tok))
payload = json.load(open("/tmp/report_m29672.json"))
st, body = req("POST", "/tensor/reports", payload, tok)
print("post status", st)
print(body[:400])
