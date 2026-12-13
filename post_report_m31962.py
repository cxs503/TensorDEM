#!/usr/bin/env python3
"""Login to the tensor platform and post the m31962 report."""
import json
import sys
import requests

BASE = "http://127.0.0.1:8010/api/v1"

def login():
    for path in ("/tensor/login", "/auth/login"):
        try:
            r = requests.post(BASE + path,
                              json={"username": "eco_admin",
                                    "password": "EcoTest!2026pass"},
                              timeout=15)
            if r.status_code == 200:
                data = r.json()
                tok = data.get("token") or data.get("access_token") or ""
                if tok:
                    return tok, path
        except Exception as e:
            print(f"login {path} failed: {e}", file=sys.stderr)
    return "", ""

def post_report(token):
    with open("/tmp/report_m31962.json") as f:
        payload = json.load(f)
    r = requests.post(BASE + "/tensor/reports",
                      headers={"Authorization": f"Bearer {token}",
                               "Content-Type": "application/json"},
                      json=payload, timeout=60)
    print("status:", r.status_code)
    print("body:", r.text[:800])

if __name__ == "__main__":
    tok, path = login()
    print("login via", path, "token len", len(tok))
    if tok:
        post_report(tok)
    else:
        print("NO TOKEN")
