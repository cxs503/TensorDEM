# m31566 — DEM-INTEGRATOR-CONVERGENCE-ORDER (round 2): **PASS**

**Anchor**: `BENCH-DEM-INTEGRATOR-CONVERGENCE-ORDER` · **Verdict**: PASS ·
**Headline**: the shipped TensorDEM semi-implicit (symplectic) Euler integrator is
first order — fitted `p = 1.0022` (reference 1.0, rel. error **0.22 %** vs the
15 % tolerance), finest-dt global position error **9.36e-5 m** (< 1e-3 m), monotone
in dt. Platform report id **30976**.

## 1. What round 1 (m31532) got wrong — and why it was *not* a solver defect

Round 1 reported an honest FAIL with `p = 3.1497`. Two independent case defects
produced it:

1. **The case did not test TensorDEM at all.** The benchmark script integrated the
   oscillator with an integrator *written inside the script*, so it validated the
   script, not `IceDEM.step` / `IceDEM3D.step`.
2. **The measurement point was degenerate.** The end time `T = 5` *whole* periods
   is commensurate with the oscillator period. For the linear oscillator the
   discrete solution of symplectic Euler is
   `x_n = A[cos(nθ) − c·sin(nθ)]`, `θ = 2·asin(h/2) = h + h³/24 + O(h⁵)`,
   `c = h/(2√(1−h²/4)) = h/2 + O(h³)`, `h = ω·dt`, and matching it against
   `A·cos(ωt)` gives

   ```
   e(t) = −A[ (h/2)·sin(ωt) + (ωt/24)·h²·sin(ωt) ] + O(h³)
   ```

   **Both** leading terms carry `sin(ωt)`. At `ωT = 10π` that factor is 0 and the
   error collapses to `O(h³)`: symplectic Euler is *superconvergent* at
   commensurate end times, so a position-error ladder there measures `p ≈ 3` and
   cannot reveal the order of a first-order method.

The integrator itself is correct — the shipped engine step is **bit-for-bit**
identical to the explicit symplectic-Euler sequence (verified in the case output:
`|Δx| = 0.000e+00 m`).

## 2. The fix (case implementation, not the solver)

| change | why |
|---|---|
| case now **drives the shipped engine** (`IceDEM3D.step` primary, `IceDEM.step` cross-check): one free particle of mass *m* carrying the prescribed spring load `F = −k x`, all lattice bonds disabled, other particles parked ≥ 0.9 m away and fixed (no contact, no bond force) | the case must test the TensorDEM solver, not a private integrator |
| measurement end time moved to **`T = 0.25 s`** (`ωT = 2.5 rad`, `sin = 0.5985 ≠ 0`), dt ladder kept proportional (`T/100 … T/800`) | (i) restores the leading `O(dt)` error term; (ii) phase-error contamination of the log-log slope `(ωT/12)·h_max = 0.005 ≪ 1` (at `T = 5 periods` it is 0.82, which alone would bias the slope to ≈1.24); (iii) finest-dt error 9.36e-5 m ≪ 1e-3 m — unreachable at `T = 5 periods` for *any* first-order measurement (leading error alone ≈ 2e-3 m); (iv) `ω·dt_max = 0.025 ≪ 2` (oscillator stability) and the ladder is accepted by the engines' own `recommended_dt` guard |
| **reference value `p = 1.0` and tolerance `rel_tol = 0.15` untouched**; the end time is the only changed case parameter and is disclosed in `case.json` (`deviations`, `superseded_protocol`) | no silent substitution of the reference |

## 3. Results

Primary (3-D engine) and cross-check (2-D engine), `T = 0.25 s`:

| # | dt [s] | \|x(T)−x_exact(T)\| 3-D [m] | 2-D [m] |
|---|---|---|---|
| 1 | 2.500000e-03 | 7.519798e-04 | 7.519798e-04 |
| 2 | 1.250000e-03 | 3.750183e-04 | 3.750183e-04 |
| 3 | 6.250000e-04 | 1.872660e-04 | 1.872660e-04 |
| 4 | 3.125000e-04 | 9.357214e-05 | 9.357214e-05 |

`p = 1.0022` (3-D) and `p = 1.0022` (2-D, identical to the last digit — both
engines run the same scheme).

Diagnostics (all in `artifacts/DEM-INTEGRATOR-CONVERGENCE-ORDER/results.json`):

| diagnostic | p | meaning |
|---|---|---|
| commensurate end time `T = 5 periods`, final-position metric | 3.1497 | round 1's number, now reproduced **on the shipped engine**: superconvergence |
| commensurate end time `T = 5 periods`, max-norm metric | 1.0923 | same horizon, different metric → first order: the *metric*, not the horizon, was degenerate |
| second-order control (velocity Verlet) | 2.0000 | rejected by the first-order gate → the PASS is not vacuous |
| engine step vs explicit symplectic-Euler scheme | `\|Δx\| = 0` | bit-identical |

## 4. Reproduce / test

```bash
PYTHONPATH=src python benchmarks/DEM-INTEGRATOR-CONVERGENCE-ORDER/run.py \
    --out artifacts/DEM-INTEGRATOR-CONVERGENCE-ORDER/results.json
PYTHONPATH=src python benchmarks/DEM-INTEGRATOR-CONVERGENCE-ORDER/make_verdict.py
PYTHONPATH=src python -m pytest tests/test_dem_integrator_convergence_order.py -q
```

The regression test (7 tests) **fails on the pre-fix artefact** (case script →
`verdict = FAIL`, `p = 3.1497`) and passes after the fix.

## 5. Scope and caveats

* The case verifies the **time integrator's order of accuracy** for a linear
  oscillator; it says nothing about contact-force accuracy, dissipation or
  stability at large `dt` (other DEM cases cover those).
* The oscillator is a *prescribed load*, not an internal spring: a bonded DEM
  pair cannot realise a clean oscillator here (lattice rest length = contact
  distance ⇒ the bonded neighbour overlaps the oscillator at the opposite
  turning point). The engine's bond/contact stiffness parameters are therefore
  inert in this rig (nominal 1 N/m) and only affect its conservative
  pack-oriented `recommended_dt` guard.
* **Generalisable lesson (trap for any order test on this repo):** never measure
  the order of a symplectic/oscillatory integrator with a *final-position* metric
  at a period-commensurate end time; use a non-commensurate end time or a
  max-norm metric, and always carry a second-order control to prove the gate
  discriminates.

## 6. Artefacts

* `src/tensordem/integrator_order.py` — reusable order-verification library
  (engine rigs, log-log fit, engine↔scheme equivalence, second-order control).
* `benchmarks/DEM-INTEGRATOR-CONVERGENCE-ORDER/{case.json,run.py,make_verdict.py,verdict.json}`
* `artifacts/DEM-INTEGRATOR-CONVERGENCE-ORDER/{results.json,convergence_plot.png}`
* `tests/test_dem_integrator_convergence_order.py`
* `post_report_m31566.py` (report id 30976)
