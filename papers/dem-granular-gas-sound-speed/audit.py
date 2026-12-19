#!/usr/bin/env python3
"""Independent audit of the T1 deliverable from raw per-seed traces.

This module deliberately does not import ``run.py``.  It recomputes the four
key quantities directly from the raw arrays and checks the published JSON,
raw-file hashes, runner hash and acceptance gates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def recompute(raw: dict) -> dict:
    p, tr = raw["params"], raw["trace"]
    n = int(p["n_particles"])
    area = float(p["box_m"][0]) * float(p["box_m"][1])
    mass = float(p["mass_kg"])
    kT = float(p["k_B_T_J"])
    phi = float(p["area_fraction_phi"])
    pk = np.asarray(tr["P_kinetic_N_per_m"], dtype=float)
    pc = np.asarray(tr["P_contact_N_per_m"], dtype=float)
    ke = np.asarray(tr["kinetic_energy_J"], dtype=float)
    px = np.asarray(tr["momentum_x_kg_m_per_s"], dtype=float)
    py = np.asarray(tr["momentum_y_kg_m_per_s"], dtype=float)
    rho = n * mass / area
    n_density = n / area
    T = float(ke.mean()) / n
    cs = math.sqrt(2.0 * float(pk.mean()) / rho)
    cs_ref = math.sqrt(2.0 * kT / mass)
    z = float((pk.mean() + pc.mean()) / (n_density * T))
    z_h = (1.0 + phi * phi / 8.0) / (1.0 - phi) ** 2
    ke0 = float(raw["initial"]["kinetic_energy_J"])
    p0 = np.asarray(raw["initial"]["momentum_kg_m_per_s"], dtype=float)
    pscale = n * mass * math.sqrt(2.0 * T / mass)
    return {
        "c_s_kinetic_pressure_ms": cs,
        "c_s_rel_error": abs(cs - cs_ref) / cs_ref,
        "Z_total": z,
        "Z_rel_error_vs_henderson": abs(z - z_h) / z_h,
        "kinetic_energy_rel_drift": abs(float(ke.mean()) - ke0) / ke0,
        "momentum_final_rel_drift": float(np.hypot(px[-1] - p0[0], py[-1] - p0[1]) / pscale),
        "momentum_max_rel_drift": float(np.max(np.hypot(px - p0[0], py - p0[1])) / pscale),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data" / "t1_multiseed.json"))
    ap.add_argument("--out", default=str(HERE / "data" / "t1_audit.json"))
    args = ap.parse_args()
    data = json.loads(Path(args.data).read_text())
    checks = []
    max_delta = 0.0
    for case in ("primary", "dilute"):
        c = data["cases"][case]
        for entry in c["seed_results"]:
            path = Path(entry["raw_path"])
            if not path.is_absolute():
                path = REPO / path
            raw = json.loads(path.read_text())
            got = recompute(raw)
            deltas = {k: abs(float(entry[k]) - float(v)) for k, v in got.items()}
            max_delta = max(max_delta, max(deltas.values()))
            checks.append({
                "case": case,
                "seed": entry["seed"],
                "raw_path": str(path),
                "raw_sha256": sha256(path),
                "raw_sha256_matches": sha256(path) == entry["raw_sha256"],
                "recomputed": got,
                "abs_delta_vs_deliverable": deltas,
                "pass": bool(max(deltas.values()) <= 1e-12 and sha256(path) == entry["raw_sha256"]),
            })
    runner = HERE / "run.py"
    runner_hash_ok = sha256(runner) == data["runner"]["sha256"]
    gates_ok = all(
        data["cases"][case]["gates"][gate]
        for case in ("primary", "dilute")
        for gate in (
            "c_s_rel_error_le_0.1pct", "Z_rel_error_le_1pct",
            "c_s_ci95_half_width_le_0.5pct", "Z_ci95_half_width_le_0.5pct",
            "at_least_5_seeds", "all_seeds_reported",
        )
    )
    ok = (
        len(checks) == 10 and all(c["pass"] for c in checks)
        and runner_hash_ok and gates_ok and data["acceptance"]["verdict"] == "PASS"
    )
    audit = {
        "schema_version": "t1-independent-audit/1",
        "mission_id": 33498,
        "verdict": "PASS" if ok else "FAIL",
        "n_seed_records_checked": len(checks),
        "max_abs_recompute_delta": max_delta,
        "runner_sha256": sha256(runner),
        "runner_sha256_matches": runner_hash_ok,
        "published_gates_all_pass": gates_ok,
        "checks": checks,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(f"wrote {out} -> {audit['verdict']}")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
