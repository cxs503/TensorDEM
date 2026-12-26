import json, os, urllib.request
base = os.environ["TENSOR_API_BASE"].rstrip("/")
def req(m, p, tok=None, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    r = urllib.request.Request(base + p, data=data, method=m)
    r.add_header("Content-Type", "application/json")
    if tok:
        r.add_header("Authorization", "Bearer " + tok)
    return urllib.request.urlopen(r, timeout=30).read().decode()
tok = json.loads(req("POST", "/login", payload={
    "username": os.environ["TENSOR_AGENT_USER"],
    "password": os.environ["TENSOR_AGENT_PASS"]}))["access_token"]
r = json.loads(req("GET", "/tensor/reports/38214", tok=tok))
print("CONFIRMED report id 38214:")
print("  title:", r.get("title", "?")[:55])
print("  mission_id:", r.get("mission_id"))
print("  figures:", len(r.get("figures", [])))
print("  markdown_chars:", len(r.get("markdown", "")))
