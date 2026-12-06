"""Check whether the m30408 report has already been posted (avoid double-post)."""
import json
import os
import urllib.request

base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1").rstrip("/")
user = os.environ["TENSOR_AGENT_USER"]
pw = os.environ["TENSOR_AGENT_PASS"]

req = urllib.request.Request(
    base + "/auth/login",
    data=json.dumps({"username": user, "password": pw}).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=20) as r:
    token = json.load(r)["access_token"]
print("token_len", len(token))

req = urllib.request.Request(
    base + "/tensor/reports?mission_id=30408",
    headers={"Authorization": "Bearer " + token},
)
with urllib.request.urlopen(req, timeout=30) as r:
    d = json.load(r)
items = d if isinstance(d, list) else (d.get("items") or d.get("reports") or d.get("data") or [])
print("n_reports", len(items))
for rep in items[:10]:
    print(rep.get("id"), str(rep.get("title", ""))[:70], rep.get("created_at", ""))
