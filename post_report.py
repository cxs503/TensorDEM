import requests
import json
import base64
from pathlib import Path

API_BASE = "http://127.0.0.1:8010/api/v1"
USER = "eco_admin"
PASS = "EcoTest!2026pass"

# Login
login_resp = requests.post(f"{API_BASE}/auth/login", json={"username": USER, "password": PASS})
token = login_resp.json().get("access_token")
if not token:
    print("Login failed:", login_resp.text)
    exit(1)

# Read report
report_md = Path("benchmarks/DEM-CLUMP-RIGID-ROTATION/REPORT.md").read_text()

# Read figure
fig_path = Path("artifacts/DEM-CLUMP-RIGID-ROTATION/fig_omega_alpha.png")
fig_b64 = base64.b64encode(fig_path.read_bytes()).decode()

# Prepare report payload
report = {
    "title": "Benchmark Audit: DEM-CLUMP-RIGID-ROTATION (R1 Independent Verification)",
    "summary": "Independent verification of TensorDEM rigid clump rotational integrator. Measured angular acceleration matches exact analytical solution to machine precision (rel. error 0.0136% vs rounded spec reference). Benchmark PASSES 1% tolerance.",
    "scenario_key": "DEM-CLUMP-RIGID-ROTATION",
    "mission_id": 31114,
    "tags": ["TensorDEM", "benchmark", "audit", "R1"],
    "markdown": report_md,
    "figures": [
        {
            "name": "omega_alpha.png",
            "caption": "Angular velocity and acceleration history for rigid clump under constant torque.",
            "png_base64": fig_b64
        }
    ]
}

# Post report
headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
resp = requests.post(f"{API_BASE}/tensor/reports", json=report, headers=headers)
print("Report posted:", resp.status_code, resp.text[:200])
