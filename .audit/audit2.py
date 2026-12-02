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

# 1) reports for mission 18939
st, reps = req("GET", "/tensor/reports?mission_id=18939")
print("reports", st, type(reps))
if isinstance(reps, dict):
    reps = reps.get("items") or reps.get("reports") or reps.get("data") or []
print("n_reports", len(reps) if isinstance(reps, list) else "?")
for rp in (reps if isinstance(reps, list) else []):
    print("---- report id", rp.get("id"), "title:", str(rp.get("title"))[:120])
    print("   scenario_key:", rp.get("scenario_key"), "mission_id:", rp.get("mission_id"), "tags:", rp.get("tags"))
    md = rp.get("markdown") or ""
    print("   md_len:", len(md))
    open("/tmp/rep_%s.md" % rp.get("id"), "w").write(md)

# 2) benchmark cases
st, bc = req("GET", "/tensor/benchmark_cases?anchor_slug=CASE-DEM-PLANE-SHEAR-MUIDI")
print("benchmark_cases", st)
print(json.dumps(bc, ensure_ascii=False)[:3000])
