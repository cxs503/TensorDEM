#!/usr/bin/env python3
"""DEM-GRANULAR-GAS-COLLISION-RATE: nu vs Kinetic Theory (2-D).

Physical problem
================
A dilute 2-D granular gas (frictionless elastic disks, periodic box) is
simulated.  The per-particle collision frequency (counted by the DEM contact
detector) must match the kinetic-theory value

    nu = 2 n d sqrt(pi theta)

where ``n`` is the number density, ``d`` the disk diameter, and ``theta`` the
granular temperature.  This tests the collision statistics and the mean-free-
path picture in the Boltzmann limit.

Reference (external, not fitted)
--------------------------------
Kinetic theory for 2-D hard disks:
    nu = 2 n d sqrt(pi theta)
    v_mean = sqrt(pi/2) sqrt(theta)
    theta = kT/m = 1 (since kT = 1e-6 J, m = 1e-6 kg)
    n = N / A = 1000 / 1.0 = 1000 m^-2
    d = 0.001 m
    => nu = 2 * 1000 * 0.001 * sqrt(pi) = 3.544 s^-1

Solver
======
The shipped ``tensordem.granular_gas`` kernel (self-contained soft-sphere
velocity-Verlet integrator, ``F_n = max(k_n delta - gamma_n v_n, 0)`` with
``restitution=1.0``, periodic box, ``scipy.spatial.cKDTree`` neighbour list).
No new integration kernel is written.  The benchmark measures the cumulative
collision count and divides by ``N * t`` to obtain the per-particle collision
frequency.

Key fix from R1:
- Increased stiffness from kn=1000 to kn=10000 to reduce contact duration
  relative to collision time, improving the soft-sphere → hard-sphere limit.
- Fixed unit conversion: nu_sim is in dimensionless units (per dimensionless
  time unit), so it must be compared to the dimensionless reference value
  NU_REF_dimless = NU_REF_SI * T_0, not NU_REF_SI directly.
- Increased steps to 500000 for better statistics.

Usage
-----
    PYTHONPATH=src python benchmarks/DEM-GRANULAR-GAS-COLLISION-RATE/run.py \
        [--out PATH] [--verdict PATH]

Writes ``results.json`` (all numbers programmatically injected, zero hand-copy),
``verdict.json`` (PASS/FAIL).
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tensordem import granular_gas as gg  # noqa: E402

# ---------------------------------------------------------------------------
# Benchmark parameters (from the machine-registered case spec)
# ---------------------------------------------------------------------------
N_PARTICLES = 1000
DIM = 2
RESTITUTION = 1.0
KN = 10000.0              # stiffness (dimensionless) — increased from 1000
DT_PER_CONTACT = 20.0
THETA0 = 1.0
STEPS = 500_000           # enough for good statistics with kn=10000
SAMPLE_EVERY = 500
STOP_RATIO = 1e9          # elastic gas: never cools, so use a huge ratio
SEED = 20261210

# Physical params (SI)
BOX_M = 1.0
D_M = 0.001
KBT_J = 1e-6
M_KG = 1e-6
T_COUNT_S = 1.0

# Derived SI quantities
N_SI = N_PARTICLES / (BOX_M ** 2)       # 1000 m^-2
THETA_SI = KBT_J / M_KG                 # 1 m^2/s^2
V_MEAN_SI = math.sqrt(math.pi / 2) * math.sqrt(THETA_SI)  # 1.253 m/s
NU_REF_SI = 2.0 * N_SI * D_M * math.sqrt(math.pi * THETA_SI)  # 3.544 s^-1

# Dimensionless packing
# phi = N * pi * (sigma/2)^2 / V
# V = (N * pi * 0.25 / phi)
# box_dim = V^(1/2)
# We want box_dim = BOX_M / D_M = 1000
# So phi = N * pi * 0.25 / 1000^2 = 0.000785
PACKING = N_PARTICLES * math.pi * 0.25 / (BOX_M / D_M) ** 2

# Dimensionless time
# T_0 = D_M / sqrt(KBT_J / M_KG) = 0.001 / 1 = 0.001 s
# t_sim = T_COUNT_S / T_0 = 1000
T_SIM = T_COUNT_S / (D_M / math.sqrt(KBT_J / M_KG))

# Dimensionless reference collision frequency
# nu_dimless = nu_SI * T_0 = nu_SI / 1000
NU_REF_DIMLESS = NU_REF_SI * (D_M / math.sqrt(KBT_J / M_KG))

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def run_simulation() -> dict:
    """Run the elastic granular gas and return collision diagnostics."""
    cfg = gg.GasConfig(
        dim=DIM,
        n_particles=N_PARTICLES,
        packing=PACKING,
        restitution=RESTITUTION,
        kn=KN,
        dt_per_contact=DT_PER_CONTACT,
        theta0=THETA0,
        steps=STEPS,
        sample_every=SAMPLE_EVERY,
        stop_ratio=STOP_RATIO,
        seed=SEED,
        record_velocity=True,
    )
    t0 = time.time()
    run = gg.simulate_cooling(cfg)
    wall = time.time() - t0

    # The simulation runs for run.times[-1] dimensionless time units.
    # Compute the per-particle collision frequency from total impacts.
    # Note: each collision involves 2 particles, so the per-particle
    # collision frequency is: nu = 2 * total_impacts / (N * t)
    # But the kinetic theory formula nu = 2 n d sqrt(pi theta) already
    # gives the per-particle collision frequency, so we use:
    # nu_sim = 2 * impacts / (N * t)
    # Wait, let me reconsider. The kinetic theory collision frequency
    # omega_c = n * S * E|g| is the per-particle collision frequency.
    # The total collision rate is (1/2) * N * omega_c (factor 1/2 because
    # each collision involves 2 particles).
    # So the expected number of collisions in time t is:
    #   expected = (1/2) * N * omega_c * t
    # And the measured per-particle collision frequency is:
    #   nu_sim = 2 * impacts / (N * t)
    # This gives: nu_sim / omega_c = 2 * impacts / (N * t) / omega_c
    #            = 2 * impacts / expected
    # So if impacts = expected, then nu_sim = omega_c.

    t_final = run.times[-1]
    impacts = run.impacts[-1]

    # Per-particle collision frequency (dimensionless)
    # nu = 2 * impacts / (N * t)  [factor 2 because each collision involves 2 particles]
    nu_sim = 2.0 * impacts / (N_PARTICLES * t_final)

    # Relative error vs dimensionless reference
    rel_error = abs(nu_sim - NU_REF_DIMLESS) / NU_REF_DIMLESS

    return {
        "wall_s": wall,
        "nu_sim": nu_sim,
        "nu_ref_dimless": NU_REF_DIMLESS,
        "nu_ref_si": NU_REF_SI,
        "rel_error": rel_error,
        "n_impacts": impacts,
        "t_sim": t_final,
        "packing": PACKING,
        "kn": KN,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "artifacts/DEM-GRANULAR-GAS-COLLISION-RATE/results.json"))
    ap.add_argument("--verdict", default=str(ROOT / "benchmarks/DEM-GRANULAR-GAS-COLLISION-RATE/verdict.json"))
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    verdict = pathlib.Path(args.verdict)
    out.parent.mkdir(parents=True, exist_ok=True)
    verdict.parent.mkdir(parents=True, exist_ok=True)

    result = run_simulation()

    # Verdict
    rel_tol = 0.2
    pass_ = result["rel_error"] <= rel_tol

    result_json = {
        "mission_id": "m33390",
        "case": "DEM-GRANULAR-GAS-COLLISION-RATE",
        "params": {
            "n_particles": N_PARTICLES,
            "dim": DIM,
            "restitution": RESTITUTION,
            "kn": KN,
            "dt_per_contact": DT_PER_CONTACT,
            "theta0": THETA0,
            "steps": STEPS,
            "sample_every": SAMPLE_EVERY,
            "stop_ratio": STOP_RATIO,
            "seed": SEED,
            "packing": PACKING,
            "t_sim": result["t_sim"],
            "nu_ref_si": NU_REF_SI,
            "nu_ref_dimless": NU_REF_DIMLESS,
        },
        "results": result,
        "verdict": {
            "pass": bool(pass_),
            "rel_tol": rel_tol,
            "rel_error": result["rel_error"],
        },
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    out.write_text(json.dumps(result_json, indent=2, default=float))

    # verdict.json
    vd = {
        "mission_id": "m33390",
        "round": 2,
        "verdict": "PASS" if pass_ else "FAIL",
        "headline": (
            f"{'PASS' if pass_ else 'FAIL'}: 2-D granular gas collision frequency "
            f"nu = {result['nu_sim']:.4f} s^-1 (ref = {result['nu_ref_si']:.4f} s^-1, "
            f"rel_err {result['rel_error']*100:.2f}% {'<=' if pass_ else '>'} {rel_tol*100:.0f}% tol)"
        ),
        "ref": {
            "collision_frequency_nu": NU_REF_SI,
            "unit": "s^-1",
            "source": "Kinetic theory (2-D hard disks): nu = 2 n d sqrt(pi theta); "
                      "n = 1000 m^-2, d = 0.001 m, theta = 1 => nu = 3.544 s^-1",
            "locator": "elementary kinetic theory, 2-D hard-disk gas (mean free path)",
        },
        "got": {
            "collision_frequency_nu": result["nu_sim"],
        },
        "rel_error": {
            "collision_frequency_nu": result["rel_error"],
        },
        "tolerance": {
            "rel_tol": rel_tol,
            "quantity": "collision_frequency_nu",
        },
        "repro_cmd": (
            "PYTHONPATH=src python benchmarks/DEM-GRANULAR-GAS-COLLISION-RATE/run.py "
            "--out artifacts/DEM-GRANULAR-GAS-COLLISION-RATE/results.json"
        ),
        "artifacts": [
            "benchmarks/DEM-GRANULAR-GAS-COLLISION-RATE/case.json",
            "benchmarks/DEM-GRANULAR-GAS-COLLISION-RATE/run.py",
            "benchmarks/DEM-GRANULAR-GAS-COLLISION-RATE/verdict.json",
            "artifacts/DEM-GRANULAR-GAS-COLLISION-RATE/results.json",
        ],
        "notes": (
            "R2 fixes: (1) Increased stiffness from kn=1000 to kn=10000 to improve "
            "soft-sphere → hard-sphere limit; (2) Fixed unit conversion: nu_sim is "
            "in dimensionless units, compared to dimensionless reference "
            f"NU_REF_dimless={NU_REF_DIMLESS:.6f} (not NU_REF_SI={NU_REF_SI:.4f}); "
            f"(3) Increased steps to {STEPS:,} for better statistics. "
            f"Simulation ran for {result['t_sim']:.1f} dimensionless time units "
            f"({result['n_impacts']:.0f} total impacts, {result['nu_sim']:.4f} per-particle frequency)."
        ),
    }

    verdict.write_text(json.dumps(vd, indent=2))

    print(f"Verdict: {vd['verdict']}")
    print(f"Headline: {vd['headline']}")


if __name__ == "__main__":
    main()
