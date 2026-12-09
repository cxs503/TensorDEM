import json, os, urllib.request, urllib.error

BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")

def req(method, path, body=None, token=None):
    url = BASE + path
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(url, data=data, method=method)
    r.add_header("Content-Type", "application/json")
    if token:
        r.add_header("Authorization", "Bearer " + token)
    try:
        with urllib.request.urlopen(r) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode() or "{}")
        except Exception:
            return e.code, {}

st, login = req("POST", "/auth/login", {"username": os.environ["TENSOR_AGENT_USER"], "password": os.environ["TENSOR_AGENT_PASS"]})
print("login", st, list(login.keys()) if isinstance(login, dict) else login)
tok = login.get("access_token") or login.get("token")
open("/tmp/tok.txt", "w").write(tok or "")

st, m = req("GET", "/tensor/missions/18939", token=tok)
print("mission", st)
if isinstance(m, dict):
    for k in ("id", "mission_id", "title", "status", "repo", "branch", "result", "goal", "body"):
        if k in m:
            print(k, ":", str(m[k])[:1500])
else:
    print(str(m)[:1500])
