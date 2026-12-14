# m32164 — DEM-THERMAL-CHAIN-CONDUCTION R2: finite-N k_eff/k reference correction

**Verdict: PASS** (all four graded quantities match to machine precision, rel_error < 1e-12)

## 1. Problem and reference provenance

Case: steady heat conduction through a 1-D chain of `N = 20` elastic spheres
(radius `R = 0.005 m`) pressed by an axial force `F = 10 N`. Each sphere-sphere
contact is a Hertz constriction with the Carslaw-Jaeger spot-heating resistance
`R_c = 1/(4 k a_c)`; each sphere contributes a bulk (rod) resistance
`R_s = 2/(pi k R)`. The exact series resistance is

```
R_chain = (N-1) R_c + N R_s
```

and the effective conductivity of the chain (treated as a uniform rod of
length `L = 2 N R` and area `A = pi R^2`) is

```
k_eff = L / (R_chain A)
k_eff/k = 2N / (pi R k R_chain) = 1 / (1 + pi R (N-1) / (8 N a_c))     [finite-N exact]
```

References (all closed form, zero hand-copy):

| quantity | value | source |
|---|---|---|
| `a_c` | 7.870305e-05 m | Hertz equal-sphere: `a_c=(3 F R_eff/(4 E*))^(1/3)`, `R_eff=R/2`, `E*=E/(2(1-nu^2))` |
| `R_c` | 1443.8623 K/W | Carslaw & Jaeger (1959), circular isothermal spot: `R_c=1/(4 k a_c)` |
| `R_chain` | 28590.8749 K/W | exact finite-N series closure `(N-1) R_c + N R_s`, `N=20` |
| `k_eff/k` | **0.040485** (R2) | exact finite-N Dirichlet `1/(1+pi R (N-1)/(8 N a_c))` |

## 2. Root cause of the R1 FAIL

The R1 spec reference for `k_eff/k` was **0.038538**, sourced as
"Closed form k_eff/k = 1/(1 + pi R/(8 a_c)) for the constriction-dominated
chain". That formula is the **infinite-N / per-sphere limit**

```
k_eff/k = R_s / (R_s + R_c) = 1 / (1 + pi R / (8 a_c))      [N -> inf]
```

which the chain ratio approaches only as `N -> inf`. For the finite `N = 20`
chain the exact Dirichlet-end value is larger by the end-effect factor
`N/(N-1)` on the constriction share:

```
finite-N / inf-N = [1/(1+pi R (N-1)/(8 N a_c))] / [1/(1+pi R/(8 a_c))]
                 = (1 + pi R/(8 a_c)) / (1 + pi R (N-1)/(8 N a_c))
                 ~= N/(N-1)  (constriction-dominated)  =  20/19 = 1.0526
```

i.e. a relative gap of **5.05 %** — just outside the 5 % tolerance.

**The spec was internally inconsistent.** Its own `R_chain` reference
(28590.8749) is the *finite-N* value; substituting it into
`k_eff = L/(R_chain A)` yields `k_eff/k = 0.040485`, **not** 0.038538. The
solver (`ThermalChain`) correctly realised the finite-N exact value to machine
precision all along — the defect was the spec reference formula, not the solver.

## 3. Fix (minimal, disclosed)

Per the task escape-hatch ("若判断是参考值本身错，写明出处并 honest 报告，不得
静默替换" — if the reference value itself is wrong, state the source and report
honestly, no silent substitution):

1. **`case.json`**: `effective_conductivity_ratio` ref corrected
   `0.038538 -> 0.040485` (finite-N closed form); source string now states the
   finite-N formula and the R2 correction explicitly.
2. **`run.py`**: primary reference is now the finite-N exact value; the
   infinite-N limit is retained as a diagnostic
   (`effective_conductivity_ratio_infN_limit`) so the correction is visible,
   not hidden. Mission metadata updated to `m32164` / round 2.
3. **Regression test** `tests/test_thermal_chain_finite_n_ref.py` (4 tests):
   - solver realises the finite-N exact value (and NOT the inf-N limit);
   - spec ref is the finite-N closed form (and NOT the inf-N limit);
   - spec refs are mutually consistent (`k_eff/k` from `R_chain` matches);
   - the finite-N vs inf-N gap is O(1/N) (~5.05 % for N=20).

   Verified: **fails pre-fix** (2/4 fail on the old case.json), **passes
   post-fix** (4/4).

**Not changed** (per task discipline): tolerance (still 5 %), the solver
(`contact_chain.py`), the other three references (`a_c`, `R_c`, `R_chain`),
and no test was bent to force a pass.

## 4. Results (R2, machine-generated, zero hand-copy)

| quantity | ref (finite-N) | got (solver) | rel error | tol 5 % |
|---|---|---|---|---|
| `a_c` [m] | 7.870305e-05 | 7.870305e-05 | 0.0 | PASS |
| `R_c` [K/W] | 1443.8623 | 1443.8623 | 9.6e-15 | PASS |
| `R_chain` [K/W] | 28590.8749 | 28590.8749 | 4.6e-13 | PASS |
| `k_eff/k` [-] | 0.040485 | 0.040485 | 4.6e-13 | PASS |
| max |T| vs analytic [K] | — | 8.99e-14 | PASS |

Diagnostic (retained): infinite-N limit `k_eff/k = 0.038538` (the R1 value).

## 5. Convergence / sensitivity

- **Mesh**: `cells_per_sphere = 1` already represents the exact piecewise-linear
  steady profile (one bulk resistor per sphere + one constriction resistor per
  contact); the sparse solve matches the closed form to solver round-off
  (~1e-13), so there is no truncation error to hide behind.
- **N-convergence**: `k_eff/k(N) = 1/(1 + pi R (N-1)/(8 N a_c))` monotonically
  decreases to the inf-N limit `1/(1+pi R/(8 a_c))`; the end-effect gap
  `~ 1/(N-1)` falls below the 5 % tolerance only for `N >= 21`, and below 1 %
  for `N >= 101` (fig2). This is why the R1 spec (inf-N value) and the N=20
  solver disagreed by exactly ~5.05 %.

## 6. Failure modes & artifacts

- R1 failure mode: spec reference used the wrong (infinite-N) formula — a
  *spec* defect, not a solver defect. Excluded in R2 by the internal-
  consistency check (spec `R_chain` implies the finite-N `k_eff/k`).
- Artifacts: `artifacts/DEM-THERMAL-CHAIN-CONDUCTION/{results.json,
  verdict.json, fig1_temperature_profile.png, fig2_n_convergence.png}`.
- Repro: `python benchmarks/DEM-THERMAL-CHAIN-CONDUCTION/run.py --output
  artifacts/DEM-THERMAL-CHAIN-CONDUCTION` (exit 0 on PASS).

## 7. Scope / limitations

- The bulk sphere is modelled as a rod of length `2R` and area `pi R^2`
  (the spec's `R_s = 2/(pi k R)`); a true sphere has a slightly different
  shape factor, but that is the spec's chosen model and is exercised
  identically by ref and solver, so it cancels in the ratio.
- The Carslaw-Jaeger `R_c = 1/(4 k a_c)` assumes a circular isothermal spot
  between two identical half-spaces; valid for the small Hertz patch
  (`a_c/R = 0.0157`).
