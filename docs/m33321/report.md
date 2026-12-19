# FAIL — DEM-VIBRATING-BED-CONVECTION R3 (m33321)

## 1. Case introduction and reference

A quasi-2-D bed of frictional discs is driven vertically by a kinematic floor.
The registered quantity is the convection-roll velocity at
`Fr = omega^2 A / g = 0.203874`. The reference is `0.07 m/s`, described in
the case as `0.3*sqrt(g*A)` with `sqrt(g*A) = 0.221472 m/s`.

**Reference audit.** The case cites Tanaka & Tsukamoto, PRL 87 (2001) 194301.
Crossref resolves `10.1103/physrevlett.87.194301` to **Looking for Self-Organized Critical Behavior in Avalanches of Slightly Cohesive Powders** by
Quintanilla, Valverde, Castellanos and Viturro, not a granular-convection
paper. The numeric `0.07 m/s` is therefore retained unchanged as the registered
reference, but treated as an unverified order-of-magnitude heuristic.

| parameter | value | unit |
|---|---:|---|
| particles | 1500 | - |
| box | 0.5 | m |
| radius | 0.002 | m |
| amplitude A | 0.005 | m |
| angular frequency omega | 20.0 | rad/s |
| Froude number Fr | 0.203874 | - |
| gravity | 9.81 | m/s^2 |
| dt | 1e-05 | s |
| end time | 10.0 | s |
| settle time | 0.5 | s |
| friction mu | 0.5 | - |
| restitution | 0.5 | - |
| damping zeta | 0.215453762 | - |
| rolling resistance | 0.05 | - |
| normal stiffness kn | 8000.0 | N/m |

## 2. Method, implementation, and predeclared design

The R3 implementation uses the validated `BidisperseBed` fast path of
`DiskSystem`. The following implementation defects were corrected:

1. the benchmark now applies a **kinematic base displacement**
   `y=A*sin(omega*t)` instead of an oscillatory velocity on a stationary wall;
2. case-spec restitution `e=0.5` is mapped to `zeta=0.215453762` with the
   repository's closed-form relation;
3. wall tangential/rolling memory is keyed by physical `(disk, segment)`
   identity rather than contact-list order;
4. the driven-base velocity is masked off stationary side-wall contacts, and
   containment follows the current base height.

The bed starts from a deterministic slightly under-packed hexagonal lattice,
relaxes for 0.5 s, and is then vibrated for
9.5 s. The primary metric is the time-averaged mean
`|v_x|` over the last 50% of the vibration phase. The x-binned mean-`v_x`
amplitude is recorded as a coherent-roll diagnostic; it is not silently
substituted for the registered metric.

**Predeclared decision rule:** PASS iff `0.049 <= v_conv <= 0.091 m/s`
(relative error <=30%). Controls: R2 velocity-only baseline, moving-all-walls,
750 vs 1500 particles, rolling resistance 0 vs 0.05, and a positive fluidisation
control at `Fr=1.223`. The full registered 1500-particle, 10 s case is the
deciding workload. No reference or tolerance was changed after seeing results.
The full design and hypothesis history are in `docs/m33321/experimental_design.md`.

**Verification.** `PYTHONPATH=src pytest -q tests/test_segregation_bed.py tests/test_dem_vibrating_bed_convection_r3.py tests/test_granular2d_wall_velocity.py tests/test_granular2d_wall_tangential_memory.py` -> 18 passed. Broader segregation checks -> 28 + 26 + 19 passed. The R3 benchmark regression suite fails 4/4 against the R2 script and passes 4/4 after the fix; logs are in `docs/m33321/evidence/`.

## 3. Numerical results

| quantity | reference | DEM | relative error | 30% gate | <3% |
|---|---:|---:|---:|:---:|:---:|
| convection_roll_velocity | 0.070000 m/s | 0.000448418851 m/s | 99.359% | FAIL | NO |
| coherent roll amplitude (diagnostic) | - | 1.07618095e-05 m/s | - | - | - |
| max observed horizontal speed (diagnostic) | - | 0.101199275 m/s | - | - | - |

The full run used 2374 steady-window samples. Wall time was
3965.4 s. The final bed y-range was
[0.00697288, 0.0485247] m.

### Controlled sensitivity probes

| job | model/control | N | Fr | mu_roll | v_conv [m/s] | coherent amp [m/s] |
|---|---|---:|---:|---:|---:|---:|
| cj13392 | moving_all | 750 | 0.204 | - | 2.11378e-06 | 4.09189e-07 |
| cj13393 | velocity_only | 750 | 0.204 | - | 0.000368281 | 0.000585923 |
| cj13394 | moving_all high-Gamma | 750 | 1.223 | - | 0.00272368 | 0.00284607 |
| cj13429 | BidisperseBed | 750 | 0.204 | 0.05 | 0.000237727 | 2.39132e-05 |
| cj13430 | BidisperseBed | 1500 | 0.204 | 0.05 | 0.000489002 | 1.30967e-05 |
| cj13431 | BidisperseBed | 750 | 0.204 | 0.0 | 0.000360249 | 0.000111708 |
| cj13432 | BidisperseBed high-Gamma | 750 | 1.223 | 0.05 | 0.00632241 | 0.00243742 |

The `Fr=0.204` probes remain orders of magnitude below the reference for both
mean speed and coherent amplitude. Increasing `Fr` to 1.223 produces clear
fluidisation and horizontal motion, confirming that the solver is not simply
frozen; it does not support the registered 0.07 m/s value at `Fr=0.204`.

## 4. Figures

Embedded figures:

- `fig_velocity_history.png` — steady-window horizontal velocity history and
  reference scale;
- `fig_particle_field.png` — final particle field coloured by horizontal
  velocity;
- `fig_vconv_compare.png` — DEM value versus the unchanged reference and the
  predeclared PASS band.

## 5. Notes, failure modes, and scope

- R2's stationary-wall velocity condition was physically incorrect and is now
  rejected by regression tests.
- The fast bed path had three independent driven-floor defects: unstable wall
  contact keys, base velocity leaking onto stationary side walls, and a fixed
  `y=0` containment floor. Each has a before-fails/after-passes unit test.
- A sparse-gas initial condition caused high-energy settling impacts; the final
  benchmark uses a packed bed and records that choice.
- `Fr=0.204<1` is a non-fluidised regime. The reference citation is mismatched,
  and the 0.3 scaling coefficient is not independently verified.
- This is a quasi-2-D driven-floor model, not a calibrated 3-D material model.
- Ecosystem friction: the knowledge engine was offline; direct read-only SQL
  access to knowledge/OSS ledgers was permission-denied; heavy runs were
  submitted to `cluster_queue` without selecting nodes.

## 6. Error judgment and conclusion

**Is the key error <3%? NO.** The measured relative
error is **99.359%**, against the benchmark's predeclared 30%
tolerance. The verdict is **FAIL**.

**fail_stage:** `convection_roll_velocity`
**failure_reason:** HONEST-FAIL: the corrected full case gives v_conv=0.000448419 m/s (rel_error=99.36% > 30%). The 750/1500-particle Fr=0.204 controls and the coherent-roll diagnostic remain orders of magnitude below 0.07 m/s, while a Fr=1.223 positive control fluidises. The cited DOI resolves to an unrelated cohesive-powder avalanche paper, so the registered 0.07 m/s reference is not independently supported for this non-fluidised regime.

**Next round:** do not tune the solver to the 0.07 m/s number. First repair the benchmark reference: provide the correct convection paper/DOI and a regime-consistent value at `Fr=0.204`, or change the registered case to a fluidised `Fr>1` workload with an independently verified reference. Preserve this R3 run as the honest baseline.

Artifacts: `benchmarks/DEM-VIBRATING-BED-CONVECTION/verdict.json`,
`artifacts/DEM-VIBRATING-BED-CONVECTION/results.json`,
`artifacts/DEM-VIBRATING-BED-CONVECTION/final_state.npz`, and
`docs/m33321/evidence/`.
