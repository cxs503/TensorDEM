#!/usr/bin/env python3
import json
import requests

url = "http://127.0.0.1:8010/api/v1/tensor/reports"
with open("login_resp.json") as f:
    token = json.load(f)["access_token"]
headers = {"Content-Type": "application/json", "Authorization": f"Bearer {token}"}

with open("report.json") as f:
    report = json.load(f)

resp = requests.post(url, headers=headers, json=report)
print("Status:", resp.status_code)
print("Response:", resp.text)
