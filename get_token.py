import requests
import json

url = "http://127.0.0.1:8010/api/v1/auth/login"
data = {"username": "eco_admin", "password": "EcoTest!2026pass"}
resp = requests.post(url, json=data)
token = resp.json().get("token")
print(token)
