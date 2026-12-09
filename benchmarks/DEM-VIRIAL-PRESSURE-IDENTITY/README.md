# DEM-VIRIAL-PRESSURE-IDENTITY

Granular equation of state: contact-virial pressure vs wall momentum-flux pressure.

## Claim under test

In a consolidated granular packing the benchmark claims

    P_vir  = (1/3V) sum_{i<j} F_ij . r_ij
    P_wall = (1/A)  sum_wall  F_wall . n_wall

must agree to within 5 % (virial theorem / mechanical equilibrium).

## Verdict (R1, m31112): FAIL — reference identity invalid under gravity

The measured relative difference is **82.0 %** (P_vir = 0.309 Pa, P_wall = 1.718 Pa)
in a consolidated packing (wall-pressure std/mean = 2.94 % < 5 %). This is **not** a
solver force-balance defect:

- the wall momentum flux equals the total weight to 0.3 % (0.1031 N vs 0.1027 N);
- the net torque is at machine noise (4e-6 N m);
- a single sphere dropped 4 radii above the floor settles at z = r with peak speed
  sqrt(2 g h) (see `tests/test_virial_pressure_identity.py`, 4/4 pass).

The two-term identity is not a valid consequence of the virial theorem for a
body-force-loaded packing. The correct static identity is the **full** virial

    C + W + G = 0,

with C = sum_{i<j} F_ij.r_ij (contact virial), W = sum_{i,w} F_iw.r_i (wall virial,
weighted by particle position), G = sum_i m_i g.r_i (gravity virial). The contact
virial C excludes the wall contacts that carry the weight, and W is not the same as
the wall momentum-flux sum, so P_vir and P_wall differ by the hydrostatic (gravity)
contribution. A 1D column of N spheres predicts P_vir/P_wall = (N-1)/(2N) -> 1/2,
i.e. a ~50 % mismatch independent of solver quality; the measured 3D ratio is 0.18.

The reference value 0.0 was not modified and the 5 % tolerance was not loosened.

## Run

    PYTHONPATH=src python benchmarks/DEM-VIRIAL-PRESSURE-IDENTITY/run.py \
        --out artifacts/DEM-VIRIAL-PRESSURE-IDENTITY/results.json

## Files

- `case.json` — machine-registered case spec.
- `run.py` — driver (consolidation + measurement + invariants).
- `results.json` — measured quantities (zero hand-copy source).
- `verdict.json` — PASS/FAIL verdict with the discriminating evidence.
- `tests/test_virial_pressure_identity.py` — regression tests (wall-convention
  hazard + solver settling + read-only diagnostics).
