#!/usr/bin/env python3
"""Login and get token."""
import requests
import json

url = 'http://127.0.0.1:8010/api/v1/tensor/login'
data = {'username': 'eco_admin', 'password': 'EcoTest!2026pass'}
resp = requests.post(url, json=data)
print(resp.status_code)
print(resp.text)
