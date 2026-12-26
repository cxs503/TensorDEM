# Independent Audit R1 — DEM-COHESIVE-BOND-TENSILE (mission 35391)

**Disposition: APPROVE (PASS)** — independent rerun reproduces the previous mission's claim;
no tampering detected.

## 1. Problem + reference provenance
Two particles joined by one BPM cohesive bond in pure tension. Reference (from spec):
delta_at_break = sigma_n_max*area/kn = 7.854000e-06 m,
fn_at_break = sigma_n_max*area = 7.854000 N, with kn=1e6 N/m, sigma_n_max=1e5 Pa, area=7.854e-5 m^2.
Provenance: `TensorDEM/models/cohesive_bond.py` `CohesiveBond.update()` (fn=kn*delta_n; sigma_n=fn/area; broken if |sigma_n|>sigma_n_max),
corroborated by the pre-existing unit test `tests/test_dem_core.py::TestCohesiveBond::test_bond_failure` and the standard BPM
strength criterion (Potyondy & Cundall 2004; not re-fetched offline).

## 2. Method
- Merged `agent/m35369` (fast-forward content) into `agent/m35391`.
- Ran the benchmark with the spec command, unmodified parameters, output to /tmp (repo config untouched).
- Independent re-implementation (`independent_check.py`) driving `CohesiveBond.update()` directly with different (v, dt), plus kn=2e6 and boundary tests.
- Tamper review via `git diff origin/main...HEAD --name-only`.

## 3. Parameters
kn=1e6 N/m, ks=5e5 N/m, sigma_n_max=1e5 Pa, sigma_s_max=1e5 Pa, area=7.854e-5 m^2,
v=0.01 m/s, dt=1e-8 s, n_steps_max=2e5, seed=42.

## 4. Ref vs got
| quantity | ref | got (rerun) | rel error | tol 5% |
|---|---|---|---|---|
| delta_at_break [m] | 7.854000e-06 | 7.854000e-06 | 6.484e-13 | PASS |
| fn_at_break [N] | 7.854000 | 7.854000 | 6.483e-13 | PASS |

Break step: n_steps=78540, t_break=7.853900e-04 s, bond_broken=True.
Error << 3%: yes (6.48e-13).

## 5. Sensitivity / convergence (independent)
- v=0.005 m/s, dt=1e-8 → delta=7.854000e-06 m (steps 157080);
  v=0.02 m/s, dt=5e-9 → delta=7.854000e-06 m (steps 78540): threshold invariant.
- kn=2e6 → delta=3.927100e-06 m (halved, ref 3.927e-6, rel err 2.546e-05);
  fn=7.8542 N (quantization overshoot ≤ kn*v*dt).
- Boundary: at exact threshold sigma_n=sigma_n_max bond does NOT break (strict `>`); just past it breaks.
- Channel isolation: pure shear past sigma_s_max breaks the bond.

## 6. Failure modes / limitations / artifacts
- Quantization: overshoot ≤ v*dt per step → rel error bound kn*v*dt/(sigma_n_max*area)=1.27e-5 at these settings.
- `--radius` default 0.01 m is inconsistent with area=pi*0.005^2 m^2, but unused by bond physics (no effect on reported values).
- Driver is a displacement-increment unit test of the failure criterion, not a full equation-of-motion DEM integration.
- KB engine (:8021) offline → keyword lookup unavailable (friction logged).
- Artifacts: `TensorDEM/benchmarks/DEM-COHESIVE-BOND-TENSILE/audit.json`, `TensorDEM/benchmarks/DEM-COHESIVE-BOND-TENSILE/results.json`, `TensorDEM/benchmarks/DEM-COHESIVE-BOND-TENSILE/verdict.json`, `TensorDEM/benchmarks/DEM-COHESIVE-BOND-TENSILE/figures/force_displacement.png`.
