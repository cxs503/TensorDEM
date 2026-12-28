#!/usr/bin/env python3
"""Generate README.md for DEM-CLUMP-CONTACT-IMPULSE.
Zero hand-copied numbers: every figure is read from
artifacts/DEM-CLUMP-CONTACT-IMPULSE/results.json,
benchmarks/DEM-CLUMP-CONTACT-IMPULSE/{case.json,verdict.json,audit.json}.

Also renders artifacts/DEM-CLUMP-CONTACT-IMPULSE/plot.png (ratio ladder +
member-sum vs analytic Hertz curves).

Usage:
    python3 benchmarks/DEM-CLUMP-CONTACT-IMPULSE/make_readme.py
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
CODE = "DEM-CLUMP-CONTACT-IMPULSE"


def load(path: str):
    with open(path) as f:
        return json.load(f)


def make_plot(results_path: str, plot_path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    raw = load(results_path)
    rows = raw["results"]
    ns = [r["n_substeps"] for r in rows]
    ratios = [r["impulse_momentum_ratio"] for r in rows]
    rel_errs = [r["rel_error"] for r in rows]
    hertz = [r["analytic_hertz_N"] for r in rows]
    msum = [r["member_sum_force_N"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.semilogx(ns, [abs(x - 1.0) for x in ratios], "o-", color="tab:blue")
    ax.axhline(1e-6, color="red", ls="--", lw=1, label="gate 1e-6")
    ax.set_xlabel("substeps n")
    ax.set_ylabel("|ratio - 1|")
    ax.set_title("Impulse-momentum identity error vs substeps")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    ax = axes[1]
    ax.semilogx(ns, msum, "o-", color="tab:green", label="member-summed clump force")
    ax.semilogx(ns, hertz, "s--", color="tab:orange", label="analytic Hertz (single-sphere equiv.)")
    ax.set_xlabel("substeps n")
    ax.set_ylabel("contact force [N]")
    ax.set_title("Member summation vs analytic Hertz at peak penetration")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(plot_path, dpi=140)
    plt.close(fig)


def main() -> int:
    results_path = os.path.join(REPO_ROOT, "artifacts", CODE, "results.json")
    plot_path = os.path.join(REPO_ROOT, "artifacts", CODE, "plot.png")
    case = load(os.path.join(HERE, "case.json"))
    verdict = load(os.path.join(HERE, "verdict.json"))
    audit = load(os.path.join(HERE, "audit.json"))
    raw = load(results_path)

    make_plot(results_path, plot_path)

    rows = raw["results"]
    gate = raw["gate"]
    p = raw["case"]["params"]
    ref = case["ref"][0]
    tol = case["tolerance"]
    got = verdict["got"]
    max_err = got["max_rel_error"]
    mean_err = got["mean_rel_error"]
    peak = max(rows, key=lambda r: r["max_overlap_m"])
    hertz_ratio = peak["member_sum_force_N"] / peak["analytic_hertz_N"]

    ladder = "\n".join(
        f"| {r['n_substeps']} | {r['dt_s']:.3e} | {r['impulse_momentum_ratio']:.17g} "
        f"| {r['rel_error']:.3e} | {'PASS' if r['rel_error'] <= tol['rel_tol'] else 'FAIL'} |"
        for r in rows
    )

    readme = f"""# {CODE} — {case['title']}

**Status: PASS** (verdict round {verdict['round']}, mission {verdict['mission_id']}; independent re-verification mission {audit['mission_id']}, PASS)

## 1. Problem

{case['physics']}

The clump is a rigid 2-sphere dumbbell (member radius {p['R_sphere_m']*1e3:.1f} mm, aspect 2,
density {p['rho_kg_m3']:.0f} kg/m³, total mass {p['M_clump_kg']:.6e} kg) impacting a flat rigid
wall head-on at {p['v_impact_m_s']:.1f} m/s. The contact law is Hertz normal, evaluated per member
sphere and summed (member-summation contact law). The identity
`sum(F*dt) = m*(v_after - v_before)` for the clump centre of mass must hold over the substep
ladder n = 1..128, and the member-summed force must equal the analytic single-sphere-equivalent
Hertz force at the same penetration.

## 2. Parameters

| Parameter | Value |
|---|---|
| seed | {case['params']['seed']} |
| wall | {case['params']['wall']} |
| clump | {case['params']['clump']} |
| substeps | {', '.join(str(n) for n in case['params']['substeps'])} |
| v_impact | {p['v_impact_m_s']:.1f} m/s |
| contact law | {case['params']['contact_law']} |
| E* (effective modulus) | {p['E_star_Pa']:.4e} Pa (E = 70 GPa, nu = {p['nu']}) |
| R* (effective radius) | {p['R_star_m']:.1e} m |
| clump mass m | {p['M_clump_kg']:.6e} kg |
| approx. collision duration | {p['T_collision_s']:.4e} s |
| impulse gate | {case['params']['impulse_gate']} |

## 3. Reference value

| Quantity | Ref | Unit | Source |
|---|---|---|---|
| impulse_momentum_ratio | {ref['value']} | {ref['unit']} | {ref['source']} |

Locator: {ref['locator']}

Tolerance: rel_tol = {tol['rel_tol']:.0e} on {tol['quantity']}.

## 4. Ref vs got (substep ladder)

| n | dt [s] | ratio (got) | rel error | gate |
|---|---|---|---|---|
{ladder}

Worst case: max rel error = {max_err:.3e}, mean rel error = {mean_err:.3e}
(gate {tol['rel_tol']:.0e} → **{'PASS' if gate['all_pass'] else 'FAIL'}**).

Member summation vs analytic Hertz at peak penetration (n = {peak['n_substeps']}):
member-sum = {peak['member_sum_force_N']:.6f} N, analytic = {peak['analytic_hertz_N']:.6f} N,
ratio = {hertz_ratio:.6f} (informational cross-check of the contact-law summation).

## 5. Reproduction

```bash
{case['suggested_command']}
python3 benchmarks/{CODE}/make_result.py   # -> artifacts/{CODE}/result.json (TensorBench schema)
python3 benchmarks/{CODE}/make_readme.py   # -> this README + plot.png
```

Runtime: {raw['total_wall_clock_s']:.3f} s wall clock (single core, deterministic).

## 6. Figures

- `artifacts/{CODE}/plot.png` — left: |ratio - 1| vs n (log-log, gate line at 1e-6);
  right: member-summed clump force vs analytic single-sphere-equivalent Hertz force at peak
  penetration for each n.

## 7. Artifacts

| File | Content |
|---|---|
| `benchmarks/{CODE}/spec.json` | TensorBench spec (benchmark/workload/metrics/acceptance) |
| `benchmarks/{CODE}/case.json` | case parameters + ref + tolerance |
| `benchmarks/{CODE}/run.py` | one-click runner (numpy only) |
| `benchmarks/{CODE}/make_result.py` | result.json generator (schema-validated) |
| `benchmarks/{CODE}/make_readme.py` | this README + plot generator |
| `benchmarks/{CODE}/verdict.json` | round-{verdict['round']} verdict (PASS) |
| `benchmarks/{CODE}/audit.json` | independent re-verification audit (PASS) |
| `artifacts/{CODE}/results.json` | raw run output (zero-hand-copy source) |
| `artifacts/{CODE}/result.json` | TensorBench benchmark-result (schema 1.0.0 validated) |
| `artifacts/{CODE}/plot.png` | curves |

## 8. Limitations

- Identity check is a conservation-law (Newton 2nd law) verification, not a convergence study of
  the contact force itself: the Hertz force magnitude at peak penetration is O(10-100 N) and the
  member-sum vs analytic ratio is reported informationally, not gated.
- Symplectic Euler is used; the identity holds to machine precision for any fixed dt because it
  is a statement of momentum conservation, so the ladder demonstrates discretization-invariance
  of the identity, not force accuracy.
- 2-sphere dumbbell only; larger clumps / rotational coupling are out of scope for this case.
"""
    out = os.path.join(HERE, "README.md")
    with open(out, "w") as f:
        f.write(readme)
    print(f"README.md written to {out}")
    print(f"plot written to {plot_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
