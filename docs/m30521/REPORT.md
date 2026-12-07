# m30521 — DEM Direct-Shear Calibration: solver/case correction (R3)

**Mission**: BENCH-DEM-DIRECT-SHEAR-MU-CALIB
**Case code**: `DEM-DIRECT-SHEAR-MU-CALIB`
**Round**: 3 (R2 = m30493 independent re-audit, FAIL)
**Verdict**: **FAIL** (honest) — the bed-prep determinism fix is in place and
regression-tested, but the deterministic bed state still lands ~10% off the
0.38 anchor. The residual gap is the chaotic bed-state sensitivity, which
requires a deterministic pair-finding kernel (out of scope for this round).

---

## 1. Problem and reference source

The benchmark calibrates the DEM contact friction so that the **macroscopic
direct-shear friction** `mu_macro = tau/sigma_n` matches the quasi-static
dense-sphere literature anchor:

- **ref** `mu_macro = 0.38` (band 0.36–0.40), `rel_tol = 10 %`.
- **Source**: GDR MiDi, *Eur. Phys. J. E* **14**, 341 (2004); Jop, Forterre &
  Pouliquen, *Nature* **441**, 727 (2006) — quasi-static effective friction of
  dense packed spheres. Independently pinned in-repo at
  `docs/GAP_DEM_FRICTION_M15159.md` and `scripts/m15159/study.py`
  (`REF_MU = 0.38`, `REF_BAND = (0.36, 0.40)`).

**Headline point**: `mu_p = 0.5`, `sigma_n = 4000 Pa` (mid-ladder).

### R2 failure (m30493 independent re-audit)

The R1 "PASS" (m30448, `mu_macro = 0.3840`, rel. error 1.06 %) was **not
reproducible**: an independent re-run (cj8252) of the *same* seed and command
gave `mu_macro = 0.49999` (rel. error 31.6 %) and tripped the G3 degeneracy
gate (`mu/mu_p = 0.99999` in [0.98, 1.02] → interface slip, bulk friction not
mobilized).

**Root cause (measured, m30493)**: the bed-preparation settle stopped at a
*chaotic* early-stop point — 11000 steps in the official run vs 12800 in the
re-run for the *same* seed. The ~1e-5 initial-bed difference was amplified by
the nonlinear contact dynamics into a ~30 % `mu_macro` swing (0.384 ↔ 0.500):
the headline sits on a sharp bifurcation between the *bulk-mobilization*
branch (μ≈0.38) and the *interface-slip* branch (μ=μ_p=0.5).

## 2. Method and implementation

The device is `tensordem.shear_cell`: a jittered-HCP bed, gravity settle,
stress-servo top platen dragged sideways, block-averaged traction sampling,
adaptive shear until the traction is stationary.

### The fix (in `prepare_bed`)

The historical settle stopped at the first point where `max|v| < settle_v_tol`
for 500 steps. That early-stop is **chaotic**: it stops at a different point in
different floating-point environments, so the bed state at shear start — and
hence `mu_macro` — was not reproducible.

The fix makes the bed preparation **deterministic**:

1. **Phase 1 (collapse)** — run the undamped gravity collapse for a **fixed**
   number of steps (the full `settle_max_time`), *not* a chaotic early-stop.
   The same seed and the same environment now always give the same collapsed
   bed.
2. **Phase 2 (settle)** — a short, **strongly-damped** settle
   (`vel *= exp(-dt/settle_damping_time)`, `settle_damping_time = 5e-4 s`,
   ~25 damping times) converges the bed to a quasi-static state and removes the
   residual velocity, so the bed handed to the shear is at rest.

The shear / consolidation phases are **unchanged** (they use the case's own
contact damping). The reference value, the tolerance, and the gates are
**unchanged**.

### Regression test

`tests/test_shear_cell_friction.py::test_prepare_bed_runs_a_deterministic_fixed_step_settle`
pins that the settle runs the full fixed protocol (not a chaotic early-stop)
and that the prepared bed is quasi-static and bit-deterministic for a fixed
seed. It **fails** on the pre-fix code (the early-stop gives
`steps < expected`) and **passes** on the fixed code.

## 3. Parameters

| parameter | value | note |
|---|---|---|
| radius | 0.005 m | spec |
| density | 2500 kg/m³ | spec |
| n_particles | 390 | spec |
| box (W×D×fill) | 0.080 × 0.064 × 0.080 m | spec |
| kn / kt_over_kn | 1e5 N/m / 0.5 | spec |
| restitution | 0.3 | spec |
| mu_p ladder | 0.3 / 0.5 / 0.7 | spec |
| sigma_n levels | 2000 / 4000 / 8000 Pa | spec |
| shear_velocity | 0.05 m/s | spec |
| shear_strain_target | 0.40 (min) | spec; adaptive to 1.50 |
| dt | 2.542e-5 s | spec |
| seed | 6107 | spec |
| settle_max_time | 0.80 s | protocol knot (fixed-step collapse) |
| settle_damping_time | 5e-4 s | **new** (phase-2 settle) |

## 4. Results (ref vs got)

Headline point (`mu_p = 0.5`, `sigma_n = 4000 Pa`), cluster node n315:

| collapse duration | bed steps | mu_macro | rel. error | verdict |
|---|---|---|---|---|
| 0.80 s (fixed, this fix) | 31963 | **0.4193** | **10.34 %** | FAIL (>10 %) |
| 0.30 s (fixed, probe) | 12294 | 0.3386 | 10.91 % | FAIL (>10 %) |
| 0.80 s (chaotic early-stop, m30448) | ~11000 | 0.3840 | 1.06 % | PASS (not reproducible) |
| 0.80 s (chaotic early-stop, m30493 re-run) | ~12800 | 0.49999 | 31.58 % | FAIL (G3 degeneracy) |

The deterministic bed state (fixed-step collapse) gives `mu_macro ≈ 0.42`
(10.3 % off the 0.38 anchor) — **just over the 10 % tolerance**. The chaotic
early-stop (pre-fix) gave 0.384 in the m30448 environment but 0.500 in the
m30493 re-run (31.6 % off) — **not reproducible**.

## 5. Convergence / sensitivity

1. **Collapse-duration sensitivity**: the deterministic bed state is sensitive
   to the collapse duration. At 0.30 s (12294 steps, close to the historical
   early-stop point) the headline gives mu_macro = 0.339; at 0.80 s (31963
   steps) it gives 0.419. The bed is quasi-static at ~11000 steps, but running
   longer re-excites it through the chaotic contact dynamics, shifting the
   headline mu_macro. This is the same chaotic sensitivity that made the
   pre-fix benchmark non-reproducible.
2. **Perturbation sensitivity**: even a 1e-6 m perturbation of the initial bed
   is amplified to ~6e-3 m in the final bed state (measured locally). The bed
   preparation is fundamentally chaotic (many local minima), so no amount of
   damping can make it robust to perturbations. The strong-damped settle phase
   (phase 2) converges the bed to a local minimum, but the local minimum
   depends on the initial state (from phase 1).

## 6. Failure modes and artifacts

**fail_stage**: `shear` (the bed preparation is now deterministic, but the
deterministic bed state gives mu_macro ≈ 0.42, which is 10.3 % off the 0.38
anchor — just over the 10 % tolerance).

**failure_reason**: the bed preparation is fundamentally chaotic (many local
minima, sensitive to the initial state and the floating-point environment).
The fixed-step approach makes it deterministic (in the same environment), but
the deterministic bed state doesn't give mu_macro = 0.38 (it gives 0.34–0.42,
depending on the collapse duration). The residual gap requires a
**deterministic pair-finding kernel** (the KD-tree query is non-deterministic
due to threading) or a **different bed-preparation protocol** (e.g., a
compaction protocol that converges to a unique state), which is out of scope
for this round.

**What was excluded this round**:
- The reference value (0.38) and the tolerance (10 %) are **unchanged**.
- The gates (G1 platen contact, G2 stationarity, G3 degeneracy) are
  **unchanged**.
- The shear / consolidation phases are **unchanged**.

**Next-round suggestions**:
1. **Deterministic pair-finding**: replace the KD-tree query with a
   deterministic grid-based method (or disable threading in the KD-tree) so
   the bed preparation is deterministic across environments.
2. **Compaction protocol**: replace the gravity collapse with a compaction
   protocol (press with a platen to a target packing fraction) that converges
   to a unique bed state.
3. **Thicker sample**: increase the sample thickness (more layers) so the
   shear band forms in the middle of the sample (not at the interface), which
   makes the measured mu_macro less sensitive to the bed state.

**Artifacts**:
- `benchmarks/DEM-DIRECT-SHEAR-MU-CALIB/headline_fix/verdict.json` (0.80 s
  fixed-step collapse, mu_macro = 0.4193, FAIL).
- `benchmarks/DEM-DIRECT-SHEAR-MU-CALIB/headline_fix2/verdict.json` (0.30 s
  fixed-step collapse, mu_macro = 0.3386, FAIL).
- `src/tensordem/shear_cell.py` (the deterministic bed-prep fix).
- `tests/test_shear_cell_friction.py` (the regression test).
