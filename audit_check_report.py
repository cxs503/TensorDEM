#!/usr/bin/env python3
"""Audit helper: verify m29646 report claim via API (no secrets echoed)."""
import json, os, urllib.request, urllib.parse

base = os.environ["TENSOR_API_BASE"].rstrip("/")
user = os.environ["TENSOR_AGENT_USER"]
pw = os.environ["TENSOR_AGENT_PASS"]

def req(method, path, payload=None, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    data = json.dumps(payload).encode() if payload is not None else None
    r = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(r, timeout=60) as resp:
            return resp.status, resp.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:300]

st, body = req("POST", "/login", {"username": user, "password": pw})
tok = json.loads(body).get("token", "") or json.loads(body).get("access_token", "")
print("login", st, "token_len", len(tok))

# 1) search reports for m29646 / MUIDI recent
for path in ["/tensor/reports?mission_id=29646", "/tensor/reports?limit=50"]:
    st, body = req("GET", path, token=tok)
    print("GET", path, "->", st)
    try:
        d = json.loads(body)
        items = d if isinstance(d, list) else d.get("items", d.get("reports", []))
        for it in items[:50]:
            mid = it.get("mission_id")
            title = (it.get("title") or "")[:80]
            if mid in (29646, None) or "m29646" in title or "MUIDI" in title.upper():
                print("  HIT id=%s mission=%s title=%s" % (it.get("id"), mid, title))
    except Exception as e:
        print("  parse err", e, body[:200])

# 2) check the claimed report id format
st, body = req("GET", "/tensor/reports/818b43da0c11", token=tok)
print("GET /tensor/reports/818b43da0c11 ->", st, body[:200])
