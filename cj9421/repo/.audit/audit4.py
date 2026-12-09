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

st, m = req("GET", "/tensor/missions/18939")
res = m.get("result") if isinstance(m, dict) else None
open("/tmp/m18939_result.json", "w").write(json.dumps(res, ensure_ascii=False, indent=1))
print("result keys:", list(res.keys()) if isinstance(res, dict) else type(res))
print(json.dumps(res, ensure_ascii=False, indent=1)[:6000])
