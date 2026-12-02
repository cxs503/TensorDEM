import requests
import json
import os

api_base = os.environ.get('TENSOR_API_BASE', 'http://127.0.0.1:8010/api/v1')
user = os.environ.get('TENSOR_AGENT_USER', 'eco_admin')
pass_ = os.environ.get('TENSOR_AGENT_PASS', '')

# Login
login_url = f"{api_base}/tensor/login"
resp = requests.post(login_url, json={"username": user, "password": pass_})
if resp.status_code == 200:
    token = resp.json().get('token')
    # Post report
    report_url = f"{api_base}/tensor/reports"
    with open('/root/tp-agent/work/m29551/report_m29551.json', 'r') as f:
        report_data = json.load(f)
    
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    resp = requests.post(report_url, headers=headers, json=report_data)
    print(f"Report status: {resp.status_code}")
    print(resp.text)
else:
    print(f"Login failed: {resp.status_code} {resp.text}")
