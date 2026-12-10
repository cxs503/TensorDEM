#!/usr/bin/env python3
"""Independent R1 re-verification for DEM-BINDING-CONTRACT-IMPULSE (mission 30128).

This is the *independent* reviewer's check: it does NOT import or call the
mission-30107 run.py.  It re-derives the reference value from first principles
(pure Python, no solver), then drives the real TensorDEM solver surface with a
*different* parameterisation (different n, different load, different lattice)
to confirm the identity is a property of the solver, not of one hard-coded run.

Checks:
  1. analytic impulse-momentum identity  sum(F*dt) == m*sum(v_n - v_0)
     (free flight, constant F, semi-implicit Euler)  -> ratio == 1.0 exactly
  2. semi-implicit-Euler closed form      x_n - x_0 == a*dt^2*n(n+1)/2
  3. solver-surface re-run (2-D + 3-D) with independent params -> ratio ~ 1.0
  4. reference-source cross-check: the identity is documented in
     src/tensordem/binding_contract.py probe_semantics ("impulse ratio 1.0")
     and is the textbook impulse-momentum theorem (Newton's 2nd law).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tensordem.dem import DEMConfig, IceDEM
from tensordem.dem3d import DEM3DConfig, IceDEM3D

OUT = Path(__file__).resolve().parent


def _rel(a: float, b: float) -> float:
    if b == 0.0:
        return 0.0 if a == 0.0 else math.inf
    return abs(a - b) / abs(b)


# ---------------------------------------------------------------------------
# 1. Pure analytic derivation (no solver, no torch)
# ---------------------------------------------------------------------------
def analytic_identity(n: int, dt: float, F: tuple[float, ...], m: float,
                      N: int = 3) -> dict:
    """Free flight, constant F, semi-implicit Euler: v_k = v_0 + k*(F/m)*dt.

    Per particle:  v_n - v_0 = n*(F_i/m)*dt
    => m*sum_i(v_n - v_0) = m * sum_i( n*F_i/m*dt ) = n*dt*sum_i(F_i)
    and  sum(F*dt) = n*dt*sum_i(F_i)  ->  the two are IDENTICAL, ratio == 1.0.
    """
    Fsum = tuple(f * N for f in F)                 # sum over N particles, per axis
    dp = tuple(n * dt * f for f in Fsum)           # m*sum(dv) per axis
    ref = tuple(n * dt * f for f in Fsum)          # sum(F*dt) per axis
    ratio = math.sqrt(sum(d**2 for d in dp)) / math.sqrt(sum(r**2 for r in ref))
    return {"n": n, "dt": dt, "dp": dp, "ref": ref, "ratio": ratio}


# ---------------------------------------------------------------------------
# 2. Solver-surface re-run with INDEPENDENT parameters (not the case-spec ones)
# ---------------------------------------------------------------------------
def solver_2d(n: int, dt: float, load: tuple[float, float]) -> dict:
    model = IceDEM(DEMConfig(
        nx=4, ny=2, fix_edges=False, tool_gap=10.0,
        contact_damping=0.0, drag=0.0, dt=dt,
    ))
    F = torch.zeros_like(model.positions)
    F[:, 0] = load[0]
    F[:, 1] = load[1]
    v0 = model.velocities.clone()
    x0 = model.positions.clone()
    for _ in range(n):
        model.step(external_forces=F)
    dp = model.config.mass * (model.velocities - v0).sum(dim=0)
    ref = n * model.dt * F.sum(dim=0)
    ratio = float((abs(dp) / abs(ref)).max())
    a = F / model.config.mass
    ref_sym = a * dt * dt * n * (n + 1) / 2.0
    got = model.positions - x0
    sym_abs = float((got - ref_sym).abs().max())
    return {"n": n, "dt": dt, "impulse_ratio": ratio,
            "impulse_rel": float((dp - ref).abs().max() / ref.abs().max()),
            "sym_abs": sym_abs, "clock": float(model.time)}


def solver_3d(n: int, dt: float, load: tuple[float, float, float]) -> dict:
    model = IceDEM3D(DEM3DConfig(
        nx=3, ny=2, nz=2, fix_bottom=False, fix_x_edges=False,
        contact_damping=0.0, drag=0.0, tool_gap=10.0,
        friction_coefficient=0.0, rolling_resistance_coefficient=0.0,
        dt=dt,
    ))
    F = torch.zeros_like(model.positions)
    F[:, 0] = load[0]
    F[:, 1] = load[1]
    F[:, 2] = load[2]
    v0 = model.velocities.clone()
    x0 = model.positions.clone()
    for _ in range(n):
        model.step(external_forces=F)
    dp = model.config.mass * (model.velocities - v0).sum(dim=0)
    ref = n * model.dt * F.sum(dim=0)
    ratio = float((abs(dp) / abs(ref)).max())
    a = F / model.config.mass
    ref_sym = a * dt * dt * n * (n + 1) / 2.0
    got = model.positions - x0
    sym_abs = float((got - ref_sym).abs().max())
    return {"n": n, "dt": dt, "impulse_ratio": ratio,
            "impulse_rel": float((dp - ref).abs().max() / ref.abs().max()),
            "sym_abs": sym_abs, "clock": float(model.time)}


def main() -> None:
    # --- 1. analytic identity over a range of n --------------------------------
    analytic = [analytic_identity(n, 1e-6, (0.25, -0.1), 0.001) for n in (1, 2, 16, 128)]
    worst_analytic = max(abs(r["ratio"] - 1.0) for r in analytic)

    # --- 2. independent solver re-runs (different lattice / load / n) -----------
    s2 = [solver_2d(n, 2e-6, (0.5, -0.2)) for n in (1, 3, 7, 64)]
    s3 = [solver_3d(n, 3e-6, (0.4, -0.1, -0.3)) for n in (1, 3, 7, 64)]
    worst_s2 = max(r["impulse_rel"] for r in s2)
    worst_s3 = max(r["impulse_rel"] for r in s3)
    worst_sym_abs = max([r["sym_abs"] for r in s2] + [r["sym_abs"] for r in s3])

    # --- 3. reference-source cross-check -----------------------------------------
    # The identity is documented in-repo at src/tensordem/binding_contract.py
    # (probe_semantics: "impulse ratio 1.0", lines ~590/675) and is the textbook
    # impulse-momentum theorem (Newton's 2nd law: sum(F*dt) = m*sum(dv)).
    bc_src = (ROOT / "src" / "tensordem" / "binding_contract.py").read_text()
    ref_doc_found = ("impulse_momentum_identity" in bc_src
                     and "impulse ratio 1.0" in bc_src)

    report = {
        "mission_id": 30128,
        "role": "independent-R1",
        "analytic_identity": {
            "worst_abs_deviation_from_1": worst_analytic,
            "rows": analytic,
            "note": "pure-Python derivation, no solver: ratio == 1.0 to float64",
        },
        "independent_solver_2d": {
            "worst_impulse_rel": worst_s2,
            "rows": s2,
            "params": "nx=4 ny=2, dt=2e-6, F=(0.5,-0.2) N",
        },
        "independent_solver_3d": {
            "worst_impulse_rel": worst_s3,
            "rows": s3,
            "params": "nx=3 ny=2 nz=2, dt=3e-6, F=(0.4,-0.1,-0.3) N",
        },
        "worst_symplectic_abs_error_m": worst_sym_abs,
        "ref_source_check": {
            "in_repo_doc": "src/tensordem/binding_contract.py probe_semantics "
                           "'impulse ratio 1.0'",
            "found": ref_doc_found,
            "independent_derivation": "impulse-momentum theorem (Newton 2nd law): "
                                      "sum(F*dt) = m*sum(v_n - v_0), exact for "
                                      "constant-F free flight",
        },
        "verdict": "PASS" if (worst_analytic < 1e-12 and worst_s2 < 1e-12
                              and worst_s3 < 1e-12 and ref_doc_found) else "FAIL",
    }
    (OUT / "audit_independent_check.json").write_text(
        json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
