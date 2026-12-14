#!/usr/bin/env python3
import json
import base64
import os
import subprocess

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
TOKEN = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiJlY29fYWRtaW4iLCJ1c2VyX2lkIjoxLCJyb2xlIjoiQURNSU4iLCJleHAiOjE3OTcyMzI3OTYsInR5cGUiOiJhY2Nlc3MiLCJpYWF0IjoxNzk3MjMwOTk2fQ.-5KjDdtY4qVBFhw2hfiunGODRLgjgADiQuK9xkz-mkA"
API_BASE = "http://127.0.0.1:8001"

# Load template
with open(os.path.join(_THIS_DIR, "report_template.json")) as f:
    report = json.load(f)

# Inject figures
for i, fig_meta in enumerate(report["figures"]):
    path = os.path.join(_THIS_DIR, fig_meta["name"])
    if os.path.exists(path):
        with open(path, 'rb') as f:
            report["figures"][i]["png_base64"] = base64.b64encode(f.read()).decode('utf-8')
    else:
        report["figures"][i]["png_base64"] = ""

# Write final report
report_path = os.path.join(_THIS_DIR, "report_final.json")
with open(report_path, 'w') as f:
    json.dump(report, f, indent=2)

# Curl
cmd = [
    "curl", "-s", "-X", "POST",
    f"{API_BASE}/tensor/reports",
    "-H", f"Authorization: Bearer {TOKEN}",
    "-H", "Content-Type: application/json",
    "-d", f"@{report_path}"
]
print("Running:", " ".join(cmd))
result = subprocess.run(cmd, capture_output=True, text=True)
print("STDOUT:", result.stdout)
print("STDERR:", result.stderr)
print("Return code:", result.returncode)
