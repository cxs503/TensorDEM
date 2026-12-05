import json
import urllib.request
import urllib.error

url = "http://127.0.0.1:8010/api/v1/tensor/login"
data = json.dumps({"username": "eco_admin", "password": "EcoTest!2026pass"}).encode()
req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req) as resp:
        token = json.loads(resp.read())["token"]
        print(f"Token: {token}")
        
        # Post report
        report_url = "http://127.0.0.1:8010/api/v1/tensor/reports"
        with open("/root/tp-agent/work/m30199/docs/report_m30199.json") as f:
            report = json.load(f)
        report_data = json.dumps(report).encode()
        req2 = urllib.request.Request(report_url, data=report_data, headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"})
        with urllib.request.urlopen(req2) as resp2:
            print(f"Report posted: {resp2.status}")
except Exception as e:
    print(f"Error: {e}")
