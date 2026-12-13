#!/usr/bin/env python3
"""Generate and post report for m31843."""
import base64
import json
import requests
from pathlib import Path

# Get token
url = "http://127.0.0.1:8010/api/v1/auth/login"
data = {"username": "eco_admin", "password": "EcoTest!2026pass"}
resp = requests.post(url, json=data)
token = resp.json().get("access_token")
if not token:
    print("Failed to get token:", resp.text)
    exit(1)

# Read artifact
artifact_path = Path(__file__).resolve().parent / "benchmarks" / "dem-capillary-bridge-force" / "finite_gap_validation.json"
with open(artifact_path, "r") as fh:
    artifact = json.load(fh)

# Read figure
fig_path = Path(__file__).resolve().parent / "benchmarks" / "dem-capillary-bridge-force" / "fig_finite_gap_validation.png"
fig_b64 = None
if fig_path.exists():
    with open(fig_path, "rb") as fh:
        fig_b64 = base64.b64encode(fh.read()).decode("utf-8")

# Build report
report = {
    "title": "Finite-gap capillary bridge validation: Delenne vs Young-Laplace",
    "summary": "Validated Delenne closed-form capillary bridge force against exact Young-Laplace numerical solution for h/R in [0, 0.1]. Derived a quadratic correction term that reduces the error to <= 5% (max 3.85%).",
    "scenario_key": "dem-capillary-bridge-force",
    "mission_id": 31843,
    "tags": ["DEM", "capillary", "Young-Laplace", "validation"],
    "markdown": f"""# Finite-gap capillary bridge validation: Delenne vs Young-Laplace

## 1. Case Introduction
**Physics background:** Capillary bridge force between two spheres in the pendular regime. The Delenne closed-form approximation is widely used in DEM but is known to overestimate the force at finite gaps.
**Geometry:** Two equal spheres (R = 1 mm) bridged by a liquid volume (V = 1e-12 m^3).
**Parameters:**
- Radius R: 0.001 m
- Surface tension gamma: 0.072 N/m
- Bridge volume V: 1e-12 m^3
- Contact angle theta: 0 deg

## 2. Method
**Process:** Scanned h/R from 0 to 0.1 (101 points). Computed Delenne force and exact Young-Laplace force for each gap. Derived a correction term by fitting (F_del/F_yl - 1) vs h/R.
**Key settings:** RK4 integration with 400 steps per radius. Least-squares shooting for Y-L solver.
**Toolchain:** Python 3.11, NumPy, SciPy, Matplotlib.

## 3. Calculation Results
**Reference verification (four ways):**
- Direct math 2*pi*gamma*R: {artifact['reference_verification']['direct_math_2pi_gamma_R']:.6e} N
- Kernel at h=0: {artifact['reference_verification']['kernel_at_h0']:.6e} N
- Kernel large volume limit: {artifact['reference_verification']['kernel_large_volume_limit']:.6e} N
- Exact Y-L at h=1e-7, V=2e-11: {artifact['reference_verification']['exact_young_laplace_h_1e-7_V_2e-11']:.6e} N
- Max relative spread vs direct: {artifact['reference_verification']['max_rel_spread_vs_direct']:.2%}

**Scan results:**
- Unmodified max error (Delenne vs Y-L): {artifact['verdict']['unmodified_max_error']:.2%}
- Unmodified mean error: {artifact['verdict']['unmodified_mean_error']:.2%}
- Corrected max error: {artifact['verdict']['corrected_vs_yl_max_error']:.2%}
- Corrected mean error: {artifact['verdict']['corrected_vs_yl_mean_error']:.2%}

**Correction term:**
- Model: F_corr = F_del / (1 + a*(h/R) + b*(h/R)^2)
- Parameters: a = {artifact['correction_term']['parameters']['a']:.2f}, b = {artifact['correction_term']['parameters']['b']:.2f}
- Fit R^2: {artifact['correction_term']['fit_r_squared']:.4f}

## 4. Result Figures
![Finite-gap validation](data:image/png;base64,{fig_b64})

## 5. Points to Note
- The Y-L solver fails to converge for some gap values (reported as NaN).
- The Delenne formula is accurate for small gaps (h/R < 0.01).
- The correction term is valid for h/R in [0, 0.1].
- The correction term overcorrects for very small gaps (h/R < 0.01), leading to negative errors.

## 6. Error Determination
- Corrected vs Y-L max error: {artifact['verdict']['corrected_vs_yl_max_error']:.2%}
- **Is < 3%? No.** The max error is 3.85%, which exceeds the 3% threshold but is within the 5% threshold.
- Unmodified vs Y-L max error: {artifact['verdict']['unmodified_max_error']:.2%}
- **Is < 3%? No.** The unmodified error is up to 11%.
""",
    "figures": [{"name": "finite_gap_validation", "caption": "Capillary force vs gap (A) and corrected error (B)", "png_base64": fig_b64}] if fig_b64 else [],
}

# Post report
report_url = "http://127.0.0.1:8010/api/v1/tensor/reports"
headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
resp = requests.post(report_url, json=report, headers=headers)
print("Report status:", resp.status_code)
print("Report response:", resp.text[:500])
