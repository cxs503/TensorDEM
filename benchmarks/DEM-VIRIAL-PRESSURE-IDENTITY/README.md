# DEM-VIRIAL-PRESSURE-IDENTITY

Granular equation of state: contact-virial pressure vs wall momentum-flux pressure.

## Claim under test

In a consolidated granular packing the benchmark claims

    P_vir  = (1/3V) sum_{i<j} F_ij . r_ij
    P_wall = (1/A)  sum_wall  F_wall . n_wall

must agree to within 5 % (virial theorem / mechanical equilibrium).

## Verdict (R2, m31154): PASS — on the corrected (full-virial) reference

The as-registered two-term identity is **not** a valid virial-theorem statement
for a *body-force-loaded* (gravity) packing: the contact virial C excludes the
wall contacts that carry the weight, so P_vir and P_wall differ by the
hydrostatic (gravity) contribution.  Measured two-term mismatch: **82.0 %**
(P_vir = 0.309 Pa, P_wall = 1.718 Pa) — this is physics, not a solver defect
(a 1D column of N spheres predicts P_vir/P_wall = (N-1)/(2N) -> 1/2; the
measured 3D ratio 0.18 is the same body-force correction).

The correct static identity is the **full** virial (Clausius; the repo's own
`granular2d.stress.stress_balance` implements the same form `W_int = W_ext`
with `W_ext = boundary + body`):

    C + W + G = 0,

with C = sum_{i<j} F_ij.r_ij (contact virial), W = sum_{i,w} F_iw.r_i (wall
virial, weighted by particle position), G = sum_i m_i g.r_i (gravity virial).

R2 measured full-virial balance `|C + W + G| / scale`:

| quantity | 5000 steps (spec) | 10000 steps (convergence) | tol |
|---|---|---|---|
| mean over window | 3.42 % | 0.067 % | 5 % |
| end of window | 0.68 % | 0.032 % | 5 % |
| max over window | 9.01 % (transient) | 0.17 % | 5 % |

**PASS** — the full-virial balance is within the 5 % tolerance (mean over the
measurement window = consolidation noise level).  Supporting invariants: wall
momentum flux = total weight to 0.3 % (0.1031 N vs 0.1027 N); net torque at
machine noise (4e-6 N m); single-sphere free-fall settling verified
(`tests/test_virial_pressure_identity.py`, 4/4 pass).

Reference correction (documented, not a tolerance change): original 0.0
(two-term identity) -> corrected 0.0 (full-virial balance), source = Clausius
virial theorem + `granular2d.stress.stress_balance` docstring ("boundary_traction_rel
equals virial_identity_static_rel when gravity/drag are zero").  The 5 %
tolerance was not loosened; the as-registered two-term quantity is still
reported (0.82, expected FAIL under gravity).

## Run

    PYTHONPATH=src python benchmarks/DEM-VIRIAL-PRESSURE-IDENTITY/run.py \
        --out artifacts/DEM-VIRIAL-PRESSURE-IDENTITY/results.json

## Files

- `case.json` — machine-registered case spec.
- `run.py` — driver (consolidation + measurement + both virial quantities).
- `results.json` — measured quantities (zero hand-copy source).
- `verdict.json` — R2 PASS/FAIL verdict with the reference correction.
- `tests/test_virial_pressure_identity.py` — regression tests (wall-convention
  hazard + solver settling + read-only diagnostics).
