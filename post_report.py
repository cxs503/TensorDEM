#!/usr/bin/env python3
import requests
import json

url = "http://127.0.0.1:8010/api/v1/tensor/reports"
with open("login_resp.json", "r") as f:
    token = json.load(f)["access_token"]
with open("tmp/report.json", "r") as f:
    data = json.load(f)

headers = {
    "Authorization": f"Bearer {token}",
    "Content-Type": "application/json"
}

resp = requests.post(url, json=data, headers=headers)
print(resp.status_code)
print(resp.text)
