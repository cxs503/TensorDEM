# m33321 — DEM-VIBRATING-BED-CONVECTION R3

**Verdict: FAIL (honest, reference defect).** The corrected full case gives
`v_conv = 0.000448418851 m/s` versus the unchanged `0.07 m/s` reference
(`99.359%` relative error; 30% tolerance). The cited DOI resolves to an
unrelated cohesive-powder avalanche paper, and `Fr=0.204<1` is non-fluidised.

## Contents

- `experimental_design.md` — predeclared decision rule, hypotheses, controls,
  confounders, stopping rule, and interpretation limits.
- `report.md` — six-section paper-style report (also posted as report `34595`).
- `make_report.py` — rebuilds and posts the report from JSON/PNG artifacts.
- `controls/` — reproducible boundary and sensitivity probes.
- `evidence/` — before/after regression logs, probe JSON, DOI audit, report
  receipt, and negative-knowledge receipt.

## Headline artifacts

- `benchmarks/DEM-VIBRATING-BED-CONVECTION/verdict.json`
- `artifacts/DEM-VIBRATING-BED-CONVECTION/results.json`
- `artifacts/DEM-VIBRATING-BED-CONVECTION/final_state.npz`
- `artifacts/DEM-VIBRATING-BED-CONVECTION/fig_velocity_history.png`
- `artifacts/DEM-VIBRATING-BED-CONVECTION/fig_particle_field.png`
- `artifacts/DEM-VIBRATING-BED-CONVECTION/fig_vconv_compare.png`

## Solver fixes

1. kinematic driven base instead of stationary-wall velocity forcing;
2. restitution-to-damping mapping for the case-spec `e=0.5`;
3. stable `(disk, wall segment)` contact-state keys;
4. driven-base velocity masked off stationary side walls;
5. containment floor follows the moving base;
6. deterministic hex-packed initial bed and full history/final-state output.

All fixes have regression tests. The benchmark reference and tolerance were not
changed.
