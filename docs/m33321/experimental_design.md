# m33321 experimental design and hypothesis record

## Decision and alternatives

**Decision:** determine whether the TensorDEM implementation can reproduce the
registered `DEM-VIBRATING-BED-CONVECTION` reference
`v_conv = 0.07 m/s` at `Fr = 0.204` within the predeclared `30%` relative
tolerance, after correcting implementation defects.

Competing explanations for the R2 failure:

1. **H1 — boundary-condition defect (leading, testable):** R2 applied an
   oscillatory velocity to a stationary wall. A kinematic base displacement is
   required; the validated `BidisperseBed` driven-floor path should be used.
2. **H2 — damping/state-bookkeeping defects (leading, testable):** R2 ignored
   the case-spec restitution, and the fast bed path assigned wall tangential
   memory by contact-list order, applied the base velocity to stationary side
   walls, and used a fixed `y=0` containment floor.
3. **H3 — reference/regime mismatch (serious alternative):** `Fr = Gamma =
   0.204 < 1`, so the bed is not fluidised. The numeric `0.07 m/s` may be a
   fluidised-regime or otherwise unsupported value. The cited DOI was also
   found to resolve to an unrelated cohesive-powder avalanche paper.
4. **H4 — resolution/duration/initial-condition limitation:** 750 particles,
   3 s, and a sparse-gas initial condition may not form a steady roll. The
   full 1500-particle, 10 s, packed-bed case is the deciding workload.
5. **H5 — postprocessing mismatch:** mean `|v_x|` is not a coherent roll
   velocity. The x-binned mean-`v_x` amplitude is therefore recorded as an
   independent diagnostic rather than silently substituted for the registered
   metric.

## Predeclared metrics and thresholds

- Primary registered metric: `v_conv = <|v_x|>` over all particles, averaged
  over the last 50% of the vibration phase.
- Coherent diagnostic: `max_x |<v_x>(x)|` from 20 x-bins.
- **PASS:** `0.049 <= v_conv <= 0.091 m/s` (inclusive), i.e. relative error
  `<= 0.30` against `0.07 m/s`.
- **FAIL:** any value outside that band. No reference value, tolerance, or
  test assertion is tuned after seeing results.
- Report discipline: explicitly answer whether the error is `<3%`; this is a
  stricter reporting question than the benchmark's 30% acceptance tolerance.

## Controls and confounders

- Baseline: R2 stationary-wall velocity-only result (`8.1086e-5 m/s`) and a
  repeated 750-particle velocity-only control.
- Boundary controls: moving-all-walls vs driven-floor with stationary side
  walls.
- Positive physical control: `Gamma = 1.223` (`A = 0.03 m`) to confirm that the
  solver can fluidise and generate horizontal motion.
- Sensitivity controls: rolling resistance `0` vs `0.05`; 750 vs 1500
  particles; 3 s probe vs 10 s full case.
- Confounders held fixed: `dt=1e-5 s`, `kn=8e3`, `mu=0.5`, `e=0.5`
  (`zeta=0.2154537619662468`), box `0.5 m`, radius `0.002 m`, seed `42`.
- Initial condition: deterministic slightly under-packed hexagonal bed; this
  avoids high-energy sparse-gas impacts and is recorded in the results.

## Repetitions, environment, and stopping rule

The solver is deterministic for a fixed seed, so the repetition strategy is a
controlled parameter/duration sweep rather than stochastic replication. All
heavy runs were submitted to `cluster_queue` without selecting a node. The
stopping rule is: complete the full registered case plus the controls above;
if the full case remains outside the band, report `HONEST-FAIL` with the
reference audit and do not alter the reference.

## Analysis and interpretation limits

- Time aggregation: arithmetic mean of sampled `mean |v_x|` in the declared
  steady window; sample interval `200 dt = 0.002 s`.
- Spatial diagnostic: time-averaged x-binned mean velocity; no curve fitting.
- Uncertainty: deterministic numerical sensitivity only; no experimental
  uncertainty is assigned to the unverified reference.
- Scope: quasi-2D frictional discs, driven-floor realization, linear
  spring-dashpot contacts. It is not a 3D container or a calibrated
  constitutive model for a specific granular material.
- Causality: controlled before/after solver tests identify implementation
  defects; the benchmark comparison alone cannot validate the literature
  reference.
