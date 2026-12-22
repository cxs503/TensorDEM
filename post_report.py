import requests
import json

# Load token
with open('login_resp.json', 'r') as f:
    token = json.load(f)['access_token']

# Load report
with open('report.json', 'r') as f:
    report = json.load(f)

# Submit report
url = "http://127.0.0.1:8010/api/v1/tensor/reports"
headers = {
    "Authorization": f"Bearer {token}",
    "Content-Type": "application/json"
}

resp = requests.post(url, json=report, headers=headers)
print(f"Status: {resp.status_code}")
print(f"Response: {resp.text}")
