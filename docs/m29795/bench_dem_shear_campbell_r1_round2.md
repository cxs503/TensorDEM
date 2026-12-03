# BENCH-DEM-SHEAR-CAMPBELL-R1 — Round 2 (m29795): honest FAIL, root cause identified

## 1. Problem and reference

**Case**: Campbell Elastic Limit — Bagnold exponent in the inertial regime
(`DEM-SHEAR-CAMPBELL-R1`, anchor `BENCH-DEM-SHEAR-CAMPBELL-R1`).

**Reference**: `n = 2` (Bagnold 1954; Campbell 2002 JFM 465:261 abstract).
In the inertial (Bagnold) regime the shear stress scales purely inertially,
`tau ~ rho d^2 gdot^2`, so the shear-rate exponent
`n = d ln tau / d ln gdot = 2`.

**Tolerance**: `rel_tol = 0.15` on `n` (i.e. `|n_got - 2| / 2 <= 0.15`).

**Setup** (fixed by `case.json`): `kn = 1.0`, `phi = 0.8`, `n_particles = 400`,
`shear_rates = [1, 2, 4, 8, 16]`, `dt_factor = 0.004`, `strain_from = 0.7`,
`strain_total = 1.4`, `seed = 20261112`.

## 2. Reproduction (round 2)

`python benchmarks/DEM-SHEAR-CAMPBELL-R1/run.py` (local, ~10 s):

| gdot | kappa | tau | mean_overlap | gates.all |
|------|-------|-----|--------------|-----------|
| 1    | 0.579 | 0.03894 | 0.189 | False |
| 2    | 0.145 | 0.03760 | 0.206 | False |
| 4    | 0.036 | 0.03632 | 0.212 | False |
| 8    | 0.009 | 0.03604 | 0.214 | False |
| 16   | 0.002 | 0.03585 | 0.214 | False |

`n_raw = -0.0299`, `n_gated = None` (0 gated points), `rel_error = 1.015` → **FAIL**.

Identical to round 1 (m29762): the measured exponent is ~0 (elastic regime),
not 2 (inertial regime).

## 3. Root cause (with evidence)

### 3.1 The system is in the elastic regime, not the inertial regime

At every shear rate the stress is dominated by elastic contact forces:

| gdot | kinetic_stress_share | tau_kinetic | tau_contact |
|------|---------------------|-------------|-------------|
| 1    | 0.08                | ~0.003      | ~0.036      |
| 16   | 0.0008              | 0.000027    | 0.0358      |

The kinetic (collisional) share is < 8 % at gdot=1 and < 0.1 % at gdot=16.
The stress is carried by the linear-spring contacts, not by the particle
kinetic energy. This is the signature of the **elastic / quasi-static** regime
(`n ~ 0`), not the **inertial (Bagnold)** regime (`n = 2`).

### 3.2 The kappa criterion mispredicts the regime for this setup

The dimensionless stiffness `kappa = kn / (rho d^3 gdot^2)` ranges from
0.579 (gdot=1) to 0.0023 (gdot=16). By the `kappa < 1` criterion, all five
points are classified as "inertial" by `elastic_limit_regime()`. Yet the
measured stress is elastic-dominated at every point.

This is not a bug in the solver — it is a **limitation of the kappa criterion**
for a linear-spring cell at high solid fraction. The kappa criterion assumes
that the elastic force is small; but with a linear spring at `phi = 0.8`, the
contact overlap is large (mean ~0.2, max ~0.5), so the elastic force
`F = kn * delta` is large even though `kn = 1` is small. The actual regime is
set by the overlap (and hence the packing), not by kappa alone.

### 3.3 Campbell (2002): no path to the inertial regime at fixed concentration

The Campbell (2002) abstract (anchored in
`benchmarks/case_dem_shear_campbell_elastic_limit/reference_anchors.json`)
states:

> "Unexpectedly, there is no path between inertial (rapid) flow and
> quasi-static flow by varying the shear rate at a fixed concentration; only
> by reducing the concentration can one cause a transition from quasi-static
> to inertial flow."

The benchmark varies the shear rate at **fixed** `phi = 0.8`. By Campbell's
result, the regime does **not** change with shear rate at fixed concentration.
The Bagnold inertial regime requires a **lower concentration**, which the
setup does not provide.

### 3.4 The linear-spring cell cannot reach the inertial regime within the validity gate

The case's own documentation (`elastic_limit_regime`, inertial branch note)
states: "a linear-spring cell only reaches it [the inertial regime] with
contact overlaps of order d". The overlap validity gate rejects
`mean_overlap_ratio > 0.12` and `max_overlap_ratio > 0.50`. The measured
overlaps (mean ~0.2, max ~0.5) are outside the gate. So the linear-spring cell
can only be in the inertial regime **outside** its validity band — a
contradiction that makes the benchmark unmeasurable as designed.

### 3.5 Ruled out (this round)

- **Time integration**: halving `dt_factor` from 0.004 to 0.001 leaves tau
  unchanged to 0.2 % (0.03585 → 0.03588). The integrator is accurate.
- **Steady state**: `steady_drift_tau` is below the gate at all points.
- **Energy audit**: `energy_defect` is small (< 0.3) at all points.
- **Stress estimator**: the virial estimator is the shared certified
  instrument (`granular2d.stress_arrays`); the energy audit closes.
- **Boundary conditions**: Lees-Edwards (no wall); no wall-layer crush.

The failure is **not** a solver bug. It is a **benchmark-design limitation**:
the setup (fixed `phi = 0.8`, varying shear rate) cannot reach the inertial
regime, by Campbell's (2002) result and by the linear-spring validity gate.

## 4. Verdict

**FAIL** (honest). The reference value `n = 2` is correct (Bagnold 1954;
Campbell 2002), but the benchmark setup cannot reach the inertial regime where
`n = 2` applies. The measured `n_raw = -0.03` is the elastic-regime value,
consistent with the physics.

## 5. Suggestions for the next round

To actually measure the Bagnold exponent `n = 2`, the benchmark must be
redesigned to reach the inertial regime. Options (in order of fidelity to the
original case statement):

1. **Reduce the concentration** (`phi`): Campbell (2002) states that the
   transition from quasi-static to inertial flow is caused by reducing the
   concentration. A sweep in `phi` (e.g. 0.5 → 0.8) at fixed shear rate would
   locate the transition and allow the Bagnold exponent to be measured in the
   inertial branch. This requires changing `case.json` (not allowed in this
   round) but is the physically correct fix.
2. **Use a different contact law**: a Hertz (nonlinear) contact law produces
   smaller overlaps at the same stiffness, which may allow the inertial regime
   to be reached within the validity gate. This requires a solver change.
3. **Accept the elastic-regime measurement**: re-anchor the reference to the
   elastic-regime exponent (`n ~ 0`) and report the Bagnold leg as
   `NOT_SUPPORTED` (as the case's own `benchmark.py` R5 leg already does).

## 6. Artifacts

- `benchmarks/DEM-SHEAR-CAMPBELL-R1/verdict.json` (rewritten this round)
- `artifacts/DEM-SHEAR-CAMPBELL-R1/results.json` (rewritten this round)
- `tests/test_dem_shear_campbell_r1_regime.py` (regression unit test)
- `docs/m29795/bench_dem_shear_campbell_r1_round2.md` (this file)
