#!/usr/bin/env python3
"""m31291: register the verified failure-mode lesson in the negative-knowledge ledger."""
import json
import os

import requests

BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
tok = open("/tmp/m31291_token.txt").read().strip()
H = {"Authorization": f"Bearer {tok}", "Content-Type": "application/json"}

body = {
    "title": ("DEM plane-shear fabric anisotropy: shear-axis a=(F11-F22)/(F11+F22) "
              "cancels to ~0 (principal axes ~47 deg off); R&B a_c needs the "
              "frame-invariant amplitude or a biaxial cell"),
    "hypothesis": ("A Lees-Edwards plane-shear cell driven to strain 1.4 (n=400, "
                   "mu=0.5, phi=0.8, seed 20261210) reaches a critical state whose "
                   "contact-normal fabric anisotropy measured in the shear axes, "
                   "a=(F11-F22)/(F11+F22), falls in the Rothenburg-Bathurst 1989 "
                   "2-D band 0.2-0.3 (midpoint 0.25)."),
    "failure_kind": "hypothesis_falsified",
    "mission_id": 31291,
    "falsification_evidence": (
        "artifacts/DEM-FABRIC-ANISOTROPY-CRIT/results.json (m31291 R1): window "
        "[0.7,1.4], 70 samples, all physics gates pass. a_shear=-0.0128 "
        "(rel_error 105% vs 0.25); F12=-0.081 dominates the deviator, principal "
        "axes at -47.3 deg to the shear axes; frame-invariant amplitude "
        "a_principal=sqrt((F11-F22)^2+(2F12)^2)/(F11+F22)=0.1625, below the band, "
        "and still drifting (first half 0.166 vs second half 0.160) -> no "
        "critical-state plateau by s=1.4. Repro: PYTHONPATH=src python "
        "benchmarks/DEM-FABRIC-ANISOTROPY-CRIT/run.py (22 s CPU)."),
    "failure_reason": (
        "Case-design frame mismatch, not a solver defect: in steady homogeneous "
        "plane shear the principal fabric axes rotate ~45-49 deg off the shear "
        "axes, so the shear-axis anisotropy cancels to ~0 by construction. The "
        "R&B 1989 a_c is the anisotropy in the loading/principal axes (in-repo "
        "implementation: scripts/m22376_fabric_validity_probe.py::"
        "tensor_anisotropy, a=hypot(Fxx-Fyy,2Fxy)). Secondary: the fabric had not "
        "plateaued by strain 1.4, so even the comparable quantity is not yet at "
        "its critical-state value."),
    "applicable_conditions": {
        "apparatus": "homogeneous Lees-Edwards plane shear (any 2-D DEM cell where shear axes != principal fabric axes)",
        "quantity": "contact-normal fabric F_ij=<n_i n_j>",
        "reference": "Rothenburg & Bathurst 1989 JMPS 37:63 a_c~0.2-0.3 (2-D)",
        "does_not_apply": "biaxial compression cells where loading axes coincide with principal axes (there the shear-axis formula equals a_c)"
    },
    "keywords": ["TensorDEM", "fabric anisotropy", "critical state",
                 "Rothenburg Bathurst", "Lees-Edwards", "plane shear",
                 "frame mismatch", "benchmark design"],
    "domain_tags": ["granular", "DEM", "benchmark"],
    "differentiation_required": [
        "declare the measured object as the frame-invariant anisotropy amplitude a=hypot(F11-F22,2F12)/(F11+F22), or",
        "use a biaxial cell (tensordem.biaxial_critical_state) so loading axes = principal axes, and",
        "extend the strain history until the fabric plateaus (critical state) before judging against the 0.2-0.3 band"
    ],
    "source_artifacts": [
        "benchmarks/DEM-FABRIC-ANISOTROPY-CRIT/case.json",
        "benchmarks/DEM-FABRIC-ANISOTROPY-CRIT/run.py",
        "benchmarks/DEM-FABRIC-ANISOTROPY-CRIT/verdict.json",
        "artifacts/DEM-FABRIC-ANISOTROPY-CRIT/results.json",
        "artifacts/DEM-FABRIC-ANISOTROPY-CRIT/fabric_anisotropy_vs_strain.png"
    ],
    "confidence": 0.85,
}

r = requests.post(f"{BASE}/tensor/negative-knowledge/register", headers=H,
                  json=body, timeout=30)
print("register status:", r.status_code)
print(r.text[:400])
