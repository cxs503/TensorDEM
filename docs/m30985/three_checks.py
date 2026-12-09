#!/usr/bin/env python3
"""m30985 开工三查: knowledge_base / negative_knowledge_ledger / oss_solutions (keywords=TensorDEM)."""
import json
import os
import urllib.request

base = os.environ["TENSOR_API_BASE"]
user = os.environ["TENSOR_AGENT_USER"]
pw = os.environ["TENSOR_AGENT_PASS"]


def post(path, payload):
    req = urllib.request.Request(
        base + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def get(path, token):
    req = urllib.request.Request(base + path, headers={"Authorization": "Bearer " + token})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


tok = post("/tensor/login", {"username": user, "password": pw}).get("token", "")
print("token_len", len(tok))
for ep in ("knowledge_base", "negative_knowledge_ledger", "oss_solutions"):
    try:
        data = get(f"/tensor/{ep}?keywords=TensorDEM", tok)
        s = json.dumps(data, ensure_ascii=False)
        print(f"== {ep}: {s[:800]}")
    except Exception as exc:
        print(f"== {ep}: ERROR {exc}")
