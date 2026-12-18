#!/usr/bin/env python3
"""Post report for m33000."""
import requests
import json
import os

# Load token
with open('login_resp.json') as f:
    token = json.load(f)['access_token']

# Load report
with open('docs/report_m33000.json') as f:
    report = json.load(f)

# Post report
url = 'http://127.0.0.1:8010/api/v1/tensor/reports'
headers = {'Authorization': f'Bearer {token}', 'Content-Type': 'application/json'}
resp = requests.post(url, json=report, headers=headers)
print(resp.status_code)
print(resp.text)
