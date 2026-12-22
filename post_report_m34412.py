#!/usr/bin/env python3
import json
import requests

url = "http://127.0.0.1:8010/api/v1/tensor/reports"
headers = {
    "Content-Type": "application/json"
}

# Login
login_url = "http://127.0.0.1:8010/api/v1/auth/login"
login_data = {"username": "eco_admin", "password": "EcoTest!2026pass"}
resp = requests.post(login_url, json=login_data)
data = resp.json()
token = data.get("access_token") or data.get("token")
if not token:
    print("Login failed:", resp.text)
    exit(1)

headers["Authorization"] = f"Bearer {token}"

# Post report
with open("docs/m34412/report.json") as f:
    report = json.load(f)

resp = requests.post(url, headers=headers, json=report)
print("Status:", resp.status_code)
print("Response:", resp.text)
