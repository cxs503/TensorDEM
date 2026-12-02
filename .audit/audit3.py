import json, os, urllib.request, urllib.error

BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
tok = open("/tmp/tok.txt").read().strip()

def req(method, path, body=None):
    url = BASE + path
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(url, data=data, method=method)
    r.add_header("Content-Type", "application/json")
    r.add_header("Authorization", "Bearer " + tok)
    try:
        with urllib.request.urlopen(r) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode() or "{}")
        except Exception:
            return e.code, {}

st, reps = req("GET", "/tensor/reports?mission_id=18939")
print("reports raw keys:", list(reps.keys()) if isinstance(reps, dict) else type(reps))
print(json.dumps(reps, ensure_ascii=False)[:2000])

# try openapi to find routes
st, oa = req("GET", "/openapi.json")
if st == 200 and isinstance(oa, dict):
    paths = [p for p in oa.get("paths", {}) if "benchmark" in p or "report" in p or "maturity" in p or "verdict" in p]
    print("routes:", paths)
