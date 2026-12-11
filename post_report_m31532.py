#!/usr/bin/env python3
import requests, json, os

API_BASE = "http://127.0.0.1:8001/api/v1"
USER = "eco_admin"
PASS = "EcoTest!2026pass"

# Login
resp = requests.post(f"{API_BASE}/auth/login", json={"username": USER, "password": PASS})
token = resp.json().get("token")
if not token:
    print("Login failed:", resp.text)
    exit(1)

# Post report
with open("/tmp/report.json") as f:
    report_data = json.load(f)

headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
resp = requests.post(f"{API_BASE}/tensor/reports", json=report_data, headers=headers)
print("Report status:", resp.status_code)
print("Response:", resp.text[:500])
