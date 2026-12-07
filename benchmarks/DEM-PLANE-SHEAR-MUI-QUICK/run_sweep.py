#!/usr/bin/env python3
"""Sweep I_range for DEM-PLANE-SHEAR-MUI-QUICK benchmark."""
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BENCH_DIR = Path(__file__).resolve().parent
SHEAR_SCRIPT = BENCH_DIR.parent / "plane_shear_mu_i" / "plane_shear_2d.py"

I_range = [0.01, 0.05, 0.1, 0.2]
seed = 20261112

results = []

for I_target in I_range:
    out_file = BENCH_DIR / f"result_I{I_target}.json"
    cmd = [
        sys.executable, str(SHEAR_SCRIPT),
        "--I", str(I_target),
        "--seed", str(seed),
        "--quick",
        "--settle-units", "20",
        "--strain-measure", "0.5",
        "--out", str(out_file)
    ]
    print(f"Running: {' '.join(cmd)}")
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO))
    if res.returncode != 0:
        print(f"ERROR: {res.stderr}")
        sys.exit(1)
    
    # Read result
    with open(out_file) as f:
        data = json.load(f)
    
    mu_bulk = data.get("mu_bulk")
    phi_gap = data.get("phi_gap")
    I_bulk = data.get("I_bulk")
    
    # Reference
    mu_ref = 0.22 + 1.0 * I_target
    nu_ref = 0.81 - 0.3 * I_target
    
    rel_error_mu = abs(mu_bulk - mu_ref) / mu_ref if mu_ref else float("nan")
    
    results.append({
        "I_target": I_target,
        "mu_bulk": mu_bulk,
        "phi_gap": phi_gap,
        "I_bulk": I_bulk,
        "mu_ref": mu_ref,
        "nu_ref": nu_ref,
        "rel_error_mu": rel_error_mu,
        "pass": rel_error_mu <= 0.1
    })
    
    print(f"  I={I_target}: mu_bulk={mu_bulk:.4f}, mu_ref={mu_ref:.4f}, rel_err={rel_error_mu:.4f}")

# Write combined results
out_path = BENCH_DIR / "results.json"
out_path.write_text(json.dumps(results, indent=2))
print(f"Results written to {out_path}")
