import json
import urllib.request
import urllib.error

url = "http://127.0.0.1:8010/api/v1/tensor/login"
data = json.dumps({"username": "eco_admin", "password": "EcoTest!2026pass"}).encode()
req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req) as resp:
        print(f"Status: {resp.status}")
        print(f"Body: {resp.read().decode()}")
except urllib.error.HTTPError as e:
    print(f"HTTP Error: {e.code}")
    print(f"Body: {e.read().decode()}")
except Exception as e:
    print(f"Error: {e}")
