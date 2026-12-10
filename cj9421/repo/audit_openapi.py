#!/usr/bin/env python3
import json, os, urllib.request
base = os.environ["TENSOR_API_BASE"].rstrip("/")
def req(method, path, payload=None, token=None):
    headers = {"Content-Type": "application/json"}
    if token: headers["Authorization"] = "Bearer " + token
    data = json.dumps(payload).encode() if payload is not None else None
    r = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(r, timeout=30) as resp:
            return resp.status, resp.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:200]
st, body = req("POST", "/login", {"username": os.environ["TENSOR_AGENT_USER"], "password": os.environ["TENSOR_AGENT_PASS"]})
tok = json.loads(body).get("token","")
st, body = req("GET", "/openapi.json", token=tok)
d = json.loads(body)
print("report paths:", [p for p in d["paths"] if "report" in p.lower()])
# check /reports endpoint spec
for p in d["paths"]:
    if p == "/reports" or p == "/tensor/reports":
        print(p, list(d["paths"][p].keys()))
