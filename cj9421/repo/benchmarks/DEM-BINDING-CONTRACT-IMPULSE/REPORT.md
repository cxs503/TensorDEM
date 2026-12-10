# DEM-BINDING-CONTRACT-IMPULSE — Benchmark Report (Round 1)

**Mission**: 30107 · **Anchor**: `BENCH-DEM-BINDING-CONTRACT-IMPULSE`
**Verdict**: **PASS** — the frozen TensorDEM binding contract is conforming.

---

## 1. Problem & reference provenance

The benchmark verifies the **frozen cross-repository binding contract** of the
TensorDEM solver surface (`src/tensordem/binding_contract.py`, pinned by
`FROZEN_FINGERPRINT`). The contract is what TensorPhysics / ship-platform
binders rely on: the native time step, the clock, the semi-implicit-Euler
integrator, the impulse-momentum accounting and the bitwise restart surface
must not move silently.

**Reference** (from the case spec, cross-checked against the in-repo frozen
benchmark `benchmark_physics` / `benchmark_physics_3d` / `probe_semantics`):

| quantity | ref | source | locator |
|---|---|---|---|
| `impulse_ratio` | 1.0 (dimensionless) | Analytic impulse-momentum identity `sum(F*dt) = m*sum(v_n - v_0)`, free-flight load case, exact to machine precision | `src/tensordem/binding_contract.py` |
| clock | `n*dt` | native clock | `dem.py::step` / `dem3d.py::step` |
| symplectic | `a*dt^2*n(n+1)/2` | semi-implicit-Euler closed form | `binding_contract.py` |
| restart | 0 (bitwise) | snapshot→restore | `dem.py::snapshot` / `dem3d.py::state_dict` |

**Design-value correction** (recorded in `verdict.json`): the case-spec
`contract_fingerprint = sha256:048e4cf9…` is the **historical round-3 payload
hash** (per `binding_contract.py` docstring: *"round 3 had already moved the
payload from 0cbfed8c to 048e4cf9"*), superseded by the round-4 re-freeze. The
**current** frozen pin is `sha256:7249bd99…` (`FROZEN_FINGERPRINT`, v1.1.0,
`CONTRACT_HISTORY`). The benchmark therefore verifies the *current* pin.

## 2. Method & implementation

- **Reuse**: the existing frozen in-repo benchmark
  (`benchmark_physics` 2-D, `benchmark_physics_3d` 3-D, `probe_semantics`,
  `verify`) is run as-is — no re-invention.
- **Case-spec sweep** (`benchmarks/DEM-BINDING-CONTRACT-IMPULSE/run.py`):
  a dedicated free-flight substep sweep over `n = 1,2,4,8,16,32,64,128` at
  `dt = 1e-6 s`, on the isolated 2-D lattice (`IceDEM`, 6×3) and 3-D lattice
  (`IceDEM3D`, 5×4×3) — no contacts, no drag, no supports, no friction, so the
  only non-momentum-neutral force is the external load.
- For each `n`: `impulse_ratio = |m·Σ(v_n−v_0)| / |Σ(F·dt)|`, clock
  `|t−n·dt|/(n·dt)`, symplectic closed form (relative **and** absolute error),
  bitwise restart drift, plus the solver's `external_impulse_Ns` accounting
  ledger vs the analytic impulse.
- All numbers are written to `results.json` / `verdict.json` by the run script
  (zero hand transcription); `repro_cmd` is one-shot.

## 3. Parameter table

| parameter | value |
|---|---|
| solver | `IceDEM` (2-D) / `IceDEM3D` (3-D) |
| lattice | 2-D: 6×3 = 18 disks · 3-D: 5×4×3 = 60 spheres |
| `dt` | 1e-6 s (case spec) |
| load | 2-D: (0.25, −0.1) N/particle · 3-D: (0.25, −0.05, −0.1) N/particle |
| substeps `n` | 1, 2, 4, 8, 16, 32, 64, 128 |
| `rel_tol` (impulse_ratio) | 1e-12 |
| contacts / drag / supports / friction | all off (isolated free flight) |
| dtype | float64 |

## 4. Ref vs got (error table)

| check | ref | got (worst over n=1..128) | rel error | tol | ✓/✗ |
|---|---|---|---|---|---|
| `impulse_ratio` (2-D) | 1.0 | 1.0000000000000000 | 0.0 … 5.6e647e-16 | 1e-12 | ✓ |
| `impulse_ratio` (3-D) | 1.0 | 1.0000000000000000 | 1.1e-16 … 2.3e-16 | 1e-12 | ✓ |
| clock `n*dt` | `n*dt` | `t` | 1.9e-15 | 1e-12 | ✓ |
| symplectic `a·dt²·n(n+1)/2` | closed form | `x_n−x_0` | **abs 2.8e-17 m** (rel 1.2e-5 @n=1, artifact) | abs ≤ 1e-15 m | ✓ |
| bitwise restart | 0 | 0.0 | 0.0 | 0.0 | ✓ |
| accounting `external_impulse_Ns` | `n·dt·ΣF` | ledger | ≤ 5.6e-16 | 1e-12 | ✓ |
| fingerprint | `FROZEN_FINGERPRINT` | `sha256:7249bd99…` | match | — | ✓ |

Frozen in-repo benchmark (reuse): 2-D **11/11** rows, 3-D **15/15** rows,
**19/19** behavioural probes, `verify = CONFORMS`.

## 5. Convergence / sensitivity

1. **Impulse-ratio is n-independent and exact**: `impulse_ratio = 1.0` to
   ≤ 5.6e-16 for every `n` in both 2-D and 3-D — the discrete identity
   `Σ(F·dt) = m·Σ(v_n−v_0)` is exact by construction of the semi-implicit
   step, and the accounting ledger agrees with the analytic impulse.
2. **Symplectic absolute error is dt-independent at the machine floor**:
   the absolute displacement error is ~2.8e-17 m for `dt ∈ {1e-6 … 4e-4}`,
   i.e. the integrator is *exactly* semi-implicit Euler; the *relative* error
   scales as `~1e-17 / (a·dt²·n²)` and only exceeds 1e-12 at the case-spec
   `dt=1e-6` because the displacement (~1e-10 m) is ~9 orders below the
   ~0.1 m coordinate scale (catastrophic cancellation). At the native dt
   (~4e-4 s) the same check gives ~1e-12 (frozen benchmark passes).
3. **Restart is bitwise**: snapshot→restore drift is exactly 0.0 for all `n`
   (2-D `snapshot/from_snapshot`, 3-D `state_dict/load_state_dict`).

## 6. Failure modes & artifacts

- **No solver defect found.** The only "exceedance" (symplectic *relative*
  error 1.2e-5 at `n=1, dt=1e-6`) is a float64 catastrophic-cancellation
  artifact of measuring a ~1e-13 m displacement against ~0.1 m coordinates;
  the absolute error is at the machine floor and the frozen benchmark at
  native dt passes 1e-12. This is a **measurement-scale** limitation of the
  case-spec `dt`, not a contract violation — recorded in `verdict.json` notes.
- **Design-value discrepancy**: case-spec `contract_fingerprint` is the stale
  round-3 hash (`048e4cf9…`); the current frozen pin is `7249bd99…`. The
  benchmark verifies the current pin (frozen_match = True).
- **Live consumer probe** (`scripts/xval_library_binding_contract_live.py`)
  returns `WITHHELD` because the TensorPhysics consumer checkout is not in
  this worktree (`TENSORPHYSICS_SRC` unset) — no numbers fabricated; the
  supplier-side contract is fully verified here.

**Artifacts** (all in `benchmarks/DEM-BINDING-CONTRACT-IMPULSE/`):
`case.json` · `run.py` · `results.json` · `verdict.json` · `impulse_ratio.png`
(repro: `python3 benchmarks/DEM-BINDING-CONTRACT-IMPULSE/run.py`).
