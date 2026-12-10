#!/usr/bin/env python3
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
print("login", st)
print("body keys:", list(json.loads(body).keys()) if body.strip().startswith("{") else body[:200])
d = json.loads(body)
for k, v in d.items():
    if k != "password":
        print(k, "=", (str(v)[:60]))
