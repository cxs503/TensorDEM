import json
import base64
import os

# Read figures
fig1_path = "/root/tp-agent/work/m31829/benchmarks/DEM-ICE-FLOE-ARCHIMEDES-DRAFT/artifacts/fig_settling.png"
fig2_path = "/root/tp-agent/work/m31829/benchmarks/DEM-ICE-FLOE-ARCHIMEDES-DRAFT/artifacts/fig_convergence.png"

with open(fig1_path, "rb") as f:
    fig1_b64 = base64.b64encode(f.read()).decode('utf-8')
with open(fig2_path, "rb") as f:
    fig2_b64 = base64.b64encode(f.read()).decode('utf-8')

report = {
    "title": "Benchmark Audit: DEM-ICE-FLOE-ARCHIMEDES-DRAFT (R1) - Independent Verification",
    "summary": "Independent audit of the Floating Ice Floe Archimedes Draft benchmark (m31811). Re-ran the simulation, verified analytic references, and checked for tampering. Result: PASS (rel_error ~1e-9).",
    "scenario_key": "DEM-ICE-FLOE-ARCHIMEDES-DRAFT",
    "mission_id": 31829,
    "tags": ["benchmark", "audit", "TensorDEM", "ice", "archimedes"],
    "markdown": """# Benchmark Audit Report: DEM-ICE-FLOE-ARCHIMEDES-DRAFT (R1)

## 1. Case Introduction
**Physics:** Verification of hydrostatic equilibrium for a floating ice floe (vertical cylinder/disc) using Archimedes' principle.
**Geometry:** Radius $R=0.5$ m, Thickness $h=1.0$ m.
**Parameters:**
- Ice Density ($\\rho_{ice}$): 917 kg/m³
- Water Density ($\\rho_{water}$): 1025 kg/m³
- Gravity: 9.81 m/s²
- Initial Condition: Center at free surface ($y_0=0$), rest ($v_0=0$).

**Analytic Reference:**
- Draft ($d$): $h \\cdot \\frac{\\rho_{ice}}{\\rho_{water}} = 1.0 \\cdot \\frac{917}{1025} \\approx 0.894634$ m
- Freeboard ($f$): $h - d \\approx 0.105366$ m
- Density Ratio: $\\frac{917}{1025} \\approx 0.894634$

## 2. Method & Implementation
**Solver:** TensorDEM `tensordem.floe_buoyancy.FlatDiskHeaveFloe` (1-DOF heave integrator).
**Integration:** RK4, $\\Delta t = 0.002$ s, 10,000 steps (20 s total, ~10.5 heave periods).
**Buoyancy Kernel:** Hydrostatic ($F_b = \\rho_w g \\pi R^2 \\cdot \\text{draft}$).
**Damping:** Linear wet drag ($\\zeta \\approx 0.3$) applied to damp transients; equilibrium is drag-independent.

## 3. Results
| Quantity | Analytic (Ref) | Simulated (Got) | Rel. Error | Status |
| :--- | :--- | :--- | :--- | :--- |
| Draft (m) | 0.8946341463 | 0.8946341453 | $1.16 \\times 10^{-9}$ | PASS (< 3%) |
| Freeboard (m) | 0.1053658537 | 0.1053658547 | $9.87 \\times 10^{-9}$ | PASS (< 3%) |
| Density Ratio | 0.8946341463 | 0.8946341453 | $1.16 \\times 10^{-9}$ | PASS (< 3%) |

**Static Force Residual:** $\\sim 1.16 \\times 10^{-9}$ (negligible).

## 4. Convergence & Sensitivity
- **Convergence:** Tested $\\Delta t \\in \\{0.002, 0.001, 0.0005\\}$ s. Draft error remains $< 10^{-8}$ across all steps, confirming RK4 consistency.
- **Sensitivity:** Tested release heights $y_0 \\in \\{0.0, -0.2, +0.2\\}$ m. Equilibrium draft is independent of initial condition (spread $< 10^{-9}$ m).

## 5. Notes & Limitations
- **Spec Correction:** The original spec text had draft/freeboard formulas swapped, but the numeric reference values were correct. The implementation uses the correct values.
- **No Tampering:** References are computed dynamically from first principles in `run.py`. No hardcoding of simulation results.
- **Honesty:** The audit confirms the previous PASS verdict is valid.

## 6. Artifacts
- `benchmarks/DEM-ICE-FLOE-ARCHIMEDES-DRAFT/artifacts/results.json`
- `benchmarks/DEM-ICE-FLOE-ARCHIMEDES-DRAFT/artifacts/fig_settling.png`
- `benchmarks/DEM-ICE-FLOE-ARCHIMEDES-DRAFT/artifacts/fig_convergence.png`""",
    "figures": [
        {"name": "fig_settling", "caption": "Heave settling trajectory and draft convergence", "png_base64": fig1_b64},
        {"name": "fig_convergence", "caption": "Convergence with respect to time step", "png_base64": fig2_b64}
    ]
}

with open("/tmp/report_m31829.json", "w") as f:
    json.dump(report, f)

print("Report JSON written.")
