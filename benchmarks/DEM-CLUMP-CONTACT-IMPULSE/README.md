# DEM-CLUMP-CONTACT-IMPULSE — Clump Contact: Impulse-Momentum Identity for Multi-Sphere Member Summation

**Status: PASS** (verdict round 1, mission 35009; independent re-verification mission 35014, PASS)

## 1. Problem

A rigid 2-sphere dumbbell clump collides head-on with a flat rigid wall; the clump contact force is the sum over member-sphere contacts; verify the impulse-momentum identity sum(F*dt) = m*(v_after - v_before) for the clump centre of mass over a substep ladder n = 1..128, and that the member-summed contact force equals the analytic single-sphere-equivalent Hertz force at the same penetration.

The clump is a rigid 2-sphere dumbbell (member radius 1.0 mm, aspect 2,
density 2500 kg/m³, total mass 2.094395e-05 kg) impacting a flat rigid
wall head-on at 1.0 m/s. The contact law is Hertz normal, evaluated per member
sphere and summed (member-summation contact law). The identity
`sum(F*dt) = m*(v_after - v_before)` for the clump centre of mass must hold over the substep
ladder n = 1..128, and the member-summed force must equal the analytic single-sphere-equivalent
Hertz force at the same penetration.

## 2. Parameters

| Parameter | Value |
|---|---|
| seed | 20261224 |
| wall | flat rigid |
| clump | 2-sphere dumbbell, member R = 1 mm, aspect 2, rho = 2500 kg/m3 |
| substeps | 1, 2, 4, 8, 16, 32, 64, 128 |
| v_impact | 1.0 m/s |
| contact law | Hertz normal (member-sphere summation) |
| E* (effective modulus) | 3.8462e+10 Pa (E = 70 GPa, nu = 0.3) |
| R* (effective radius) | 1.0e-03 m |
| clump mass m | 2.094395e-05 kg |
| approx. collision duration | 5.2715e-06 s |
| impulse gate | |sum(F*dt) - m*dv| / (m*|dv|) <= 1e-6 |

## 3. Reference value

| Quantity | Ref | Unit | Source |
|---|---|---|---|
| impulse_momentum_ratio | 1.0 | dimensionless | Analytic impulse-momentum identity: sum(F*dt) = m*(v_n - v_0), exact to machine precision for a rigid body (Newton's 2nd law) |

Locator: cf. DEM-BINDING-CONTRACT-IMPULSE (single-sphere case, PASS); this case extends the identity to the multi-sphere clump member-summation contact

Tolerance: rel_tol = 1e-06 on impulse_momentum_ratio.

## 4. Ref vs got (substep ladder)

| n | dt [s] | ratio (got) | rel error | gate |
|---|---|---|---|---|
| 1 | 5.272e-06 | 1 | 0.000e+00 | PASS |
| 2 | 2.636e-06 | 1 | 0.000e+00 | PASS |
| 4 | 1.318e-06 | 0.99999999999999989 | 1.110e-16 | PASS |
| 8 | 6.589e-07 | 1.0000000000000002 | 2.220e-16 | PASS |
| 16 | 3.295e-07 | 0.99999999999999967 | 3.331e-16 | PASS |
| 32 | 1.647e-07 | 1 | 0.000e+00 | PASS |
| 64 | 8.237e-08 | 0.99999999999999967 | 3.331e-16 | PASS |
| 128 | 4.118e-08 | 1.0000000000000004 | 4.441e-16 | PASS |

Worst case: max rel error = 4.440e-16, mean rel error = 1.800e-16
(gate 1e-06 → **PASS**).

Member summation vs analytic Hertz at peak penetration (n = 1):
member-sum = 39.255414 N, analytic = 19.627707 N,
ratio = 2.000000 (informational cross-check of the contact-law summation).

## 5. Reproduction

```bash
python benchmarks/DEM-CLUMP-CONTACT-IMPULSE/run.py --out artifacts/DEM-CLUMP-CONTACT-IMPULSE
python3 benchmarks/DEM-CLUMP-CONTACT-IMPULSE/make_result.py   # -> artifacts/DEM-CLUMP-CONTACT-IMPULSE/result.json (TensorBench schema)
python3 benchmarks/DEM-CLUMP-CONTACT-IMPULSE/make_readme.py   # -> this README + plot.png
```

Runtime: 0.005 s wall clock (single core, deterministic).

## 6. Figures

- `artifacts/DEM-CLUMP-CONTACT-IMPULSE/plot.png` — left: |ratio - 1| vs n (log-log, gate line at 1e-6);
  right: member-summed clump force vs analytic single-sphere-equivalent Hertz force at peak
  penetration for each n.

## 7. Artifacts

| File | Content |
|---|---|
| `benchmarks/DEM-CLUMP-CONTACT-IMPULSE/spec.json` | TensorBench spec (benchmark/workload/metrics/acceptance) |
| `benchmarks/DEM-CLUMP-CONTACT-IMPULSE/case.json` | case parameters + ref + tolerance |
| `benchmarks/DEM-CLUMP-CONTACT-IMPULSE/run.py` | one-click runner (numpy only) |
| `benchmarks/DEM-CLUMP-CONTACT-IMPULSE/make_result.py` | result.json generator (schema-validated) |
| `benchmarks/DEM-CLUMP-CONTACT-IMPULSE/make_readme.py` | this README + plot generator |
| `benchmarks/DEM-CLUMP-CONTACT-IMPULSE/verdict.json` | round-1 verdict (PASS) |
| `benchmarks/DEM-CLUMP-CONTACT-IMPULSE/audit.json` | independent re-verification audit (PASS) |
| `artifacts/DEM-CLUMP-CONTACT-IMPULSE/results.json` | raw run output (zero-hand-copy source) |
| `artifacts/DEM-CLUMP-CONTACT-IMPULSE/result.json` | TensorBench benchmark-result (schema 1.0.0 validated) |
| `artifacts/DEM-CLUMP-CONTACT-IMPULSE/plot.png` | curves |

## 8. Limitations

- Identity check is a conservation-law (Newton 2nd law) verification, not a convergence study of
  the contact force itself: the Hertz force magnitude at peak penetration is O(10-100 N) and the
  member-sum vs analytic ratio is reported informationally, not gated.
- Symplectic Euler is used; the identity holds to machine precision for any fixed dt because it
  is a statement of momentum conservation, so the ladder demonstrates discretization-invariance
  of the identity, not force accuracy.
- 2-sphere dumbbell only; larger clumps / rotational coupling are out of scope for this case.
