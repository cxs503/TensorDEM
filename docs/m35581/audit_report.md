# Independent Review R1 — DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP (m35581, reviewing m35565)

**Verdict: FAIL** — the round-1 PASS is a tautological closed-form evaluation, not a DEM validation. Reference/tolerance were not tampered with and the arithmetic reproduces, but the case exercises no DEM integration, ignores its own `n_particles` parameter, sits in a stale nested package copy, and its per-particle buoyancy path fails the 5% gate by 19%–155%.

---

## 1. Case introduction and reference provenance

**Case**: rigid circular-disk floating ice floe (R = 1 m, t = 0.2 m, rho_w = 1025 kg/m³, g = 9.81 m/s²), settled at four ice/water density ratios [0.7, 0.8, 0.9, 0.95]; the settled freeboard fraction f/t must equal the Archimedes value.

**Reference**: Archimedes hydrostatic balance for a flat disk,
`f/t = 1 - rho_i/rho_w` (from `rho_w g A_wp d = rho_i A_wp t g`), with tolerance `rel_tol = 0.05` at every ratio. Spec ref value 0.1 at ratio 0.9 is reproduced by the formula.

**Independent provenance check**:
- Formula independently re-derived from first principles (vertical force balance; independent of disk area and shape) — **confirmed**.
- In-repo independent corroboration of the same anchor: `docs/m31829/report.md` (draft = h·917/1025 = 0.894634 m, freeboard = 0.105366 m), `docs/m30655/audit_report.md` (freeboard_fraction ref 0.1), `docs/H1_BROKEN_ICE_DEM_ROUND2.md` (V_sub/V = rho_i/rho_w), and the canonical `benchmarks/DEM-ICE-FLOE-ARCHIMEDES-SWEEP/case.json` (draft = ratio·t ladder on the same four ratios).
- **Not verifiable offline**: the cited locators ISO 19906:2010 Annex A and Faltinsen 1990 Ch. 4 could not be opened from this sandbox (no standard text/network; `knowledge_base` and `negative_knowledge_ledger` tables return `permission denied` for this role). The cited Faltinsen title "Ocean Hydrodynamics" does not match the standard work *Sea Loads on Ships and Offshore Structures* (1990) — a citation-hygiene defect, not a value defect.

## 2. Method, implementation and what was actually executed

| Step | Command / probe | Result |
|---|---|---|
| Relay | `git merge --no-edit agent/m35565` | fast-forward of 2 commits (no conflict) |
| Rerun round-1 repro | `cd TensorDEM && PYTHONPATH=.. python benchmarks/DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP/run.py --out /tmp/audit_rerun.json` | PASS, identical to committed `results.json` |
| Spec suggested command (repo root) | `PYTHONPATH=src python benchmarks/DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP/run.py` | **FileNotFoundError** — case is not in repo-root `benchmarks/` |
| Independent probes | `PYTHONPATH=src:. python docs/m35581/independent_check.py` | JSON evidence `docs/m35581/independent_check.json` |
| Diff audit | `git diff main...HEAD --stat` | only 5 files (4 new case files in nested `TensorDEM/` + `report.json`); no model/test/gate edits |

### How round-1 obtains `got`
`run.py` constructs a `DEMEngine`, then for each ratio bisects `RigidHeaveFloe.net_force(y)` over `y ∈ [-t, +t]` to `|F|/(mg) < 1e-6`. `net_force` calls `RigidHeaveFloe.submerged_volume` = **closed form** `A_wp*(water_level - (y - h/2))` for the cylinder. Setting `rho_w g A_wp (wl - y + h/2) = rho_i A_wp h g` gives
`y_eq = wl + h/2 - (rho_i/rho_w) h`, hence `freeboard = y_eq + h/2 - wl = (1 - rho_i/rho_w) h` **identically**. The bisection root is therefore the reference expression itself; the ~1e-6 residual is only the bracket resolution. **The engine is never stepped** (`dt`, `damping`, `k_n_override`, `mu` are unused), and the DEM-facing `submerged_volume_particles` is never called.

### Wrong package tree
Round-1 files live in the stale nested copy `TensorDEM/benchmarks/DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP/` and import the legacy nested package `TensorDEM.models.floe_buoyancy`. The shipping package is `src/tensordem` (which contains `FlatDiskHeaveFloe` and the flat-disk anchors). `run.py`'s own `sys.path.insert` points one level too shallow (adds `<root>/TensorDEM`, while `import TensorDEM.*` needs `<root>` on the path); the repro command works only thanks to `PYTHONPATH=..` with `cwd = TensorDEM/`.

## 3. Parameter table (as run)

| Parameter | Value | Source |
|---|---|---|
| g | 9.81 m/s² | case.json |
| rho_water | 1025.0 kg/m³ | case.json |
| floe | circular disk, R = 1.0 m, t = 0.2 m | case.json (R, t hardcoded in run.py) |
| density ratio sweep | 0.7, 0.8, 0.9, 0.95 | case.json |
| n_particles (declared) | 500 | case.json — **never read by run.py** |
| particle_radius | 0.02 m | run.py → actual locked cluster = 11742 particles |
| settle | static bisection, 50 iters, `|F|/(mg) < 1e-6` | case.json / run.py |
| tolerance | rel_tol = 0.05 at every ratio | case.json (matches spec) |
| seed | 20261224 | unused (deterministic, no RNG) |

## 4. Comparison table: ref vs got vs independent probes

| Density ratio | Ref f/t | Round-1 rerun got | Rel. error (independent) | < 5% gate? | DEM device (consistent mass) | DEM device rel. error |
|---|---|---|---|---|---|---|
| 0.70 | 0.3000 | 0.30000019 | 6.36e-07 | ✅ (tautology) | 0.24257 | 19.1% ❌ |
| 0.80 | 0.2000 | 0.20000076 | 3.81e-06 | ✅ (tautology) | 0.15743 | 21.3% ❌ |
| 0.90 | 0.1000 | 0.10000038 | 3.81e-06 | ✅ (tautology) | 0.01341 | 86.6% ❌ |
| 0.95 | 0.0500 | 0.04999924 | 1.53e-05 | ✅ (tautology) | -0.02735 | 154.7% ❌ |

Independent rel-error recomputation (from `1 - rho_i/rho_w` vs rerun `got`) matches the committed `results.json`/`verdict.json` figures bit-for-bit. However, the ✅ column is not evidence for a solver: it is the algebraic identity above evaluated numerically.

**Tammper check (no falsification found)**: `case.json` ref value 0.1 and `rel_tol` 0.05 match the mission spec verbatim; `got` is bisection output, not a literal; no existing model, test, or gate file was edited (only 4 new files + `report.json`). Minor cosmetic issue: `verdict.json` rounds `got` to one decimal and reports `rel_error: 0.0` while `results.json` carries 6.4e-07 … 1.5e-05.

**Figure**: `docs/m35581/freeboard_audit.png` — left: freeboard fraction vs density ratio (Archimedes ref, round-1 rerun, per-particle device); right: error on log scale vs the 5% gate (round-1 error ~1e-6 from symmetry with the ref, per-particle device 0.19–1.55, far above the gate).

## 5. Convergence / sensitivity and failure modes

1. **Self-consistency (tautology)**: the residual is purely bracket resolution; tightening the bisection bracket changes the "error" without changing the physics — a convergence study on this case would only measure golden-section arithmetic, not the solver.
2. **Model-layer sensitivity**: replacing the closed-form `submerged_volume` with the model's own per-particle device (`submerged_volume_particles`) changes the settled freeboard fraction drastically — errors 19.1% / 21.3% / 86.6% / 154.7% with a consistent mass, and **no equilibrium at all** with the class's own `total_mass = density · V_cylinder` (weight exceeds maximum particle-sum buoyancy at every ratio ≥ 0.7, since the cluster's particle volume sum is only 0.39348 m³ = 62.62% of the exact 0.62832 m³ cylinder volume). The class's mass and its per-particle buoyancy are mutually inconsistent, and the benchmark avoids exposing this by calling the closed form.
3. **Parameter sensitivity**: `n_particles = 500` in `case.json` is ignored (actual cluster 11742). Sweeping the declared parameter would show zero effect — it is dead metadata.
4. **Packaging failure mode**: the case is not discoverable at the spec's path (`benchmarks/...` at repo root); the repro command in `verdict.json` needs `cwd = TensorDEM/` and `PYTHONPATH=..`; running it from the repo root fails with FileNotFoundError. The tested code is the unmaintained nested copy of the package, not `src/tensordem`.
5. **Redundancy**: the canonical `benchmarks/DEM-ICE-FLOE-ARCHIMEDES-SWEEP` (m31684 R3 PASS, 0.52 s rerun) already sweeps the same four density ratios for R = 1, t = 0.2 with draft and heave-period gates on the shipping `FlatDiskHeaveFloe`; the new case adds no capability.

## 6. Error judgment and disposition

| Claim | Status |
|---|---|
| Arithmetic reproduces round-1 numbers | ✅ reproduced bit-for-bit |
| Ref value matches spec and Archimedes physics | ✅ confirmed (in-repo independent corroboration; cited standards locators not verifiable offline) |
| Ref/tolerance tampered or got hardcoded | ✅ no evidence |
| "Validates the buoyancy model implementation" | ❌ **not supported** — bisects a closed-form identity equal to the reference |
| DEM engine / particles exercised | ❌ engine never stepped; `n_particles=500` ignored; per-particle device unused and inconsistent |
| Case placed at spec path / uses shipping package | ❌ nested stale `TensorDEM/` copy; spec command fails from repo root |
| < 3% error criterion | N/A for a tautology; the actual per-particle DEM device is 19–155% off (> 15% = unacceptable) |

**Disposition: request changes (FAIL).** Required remediation:
1. Move the case to repo-root `benchmarks/DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP/` and import the shipping `src/tensordem` (`FlatDiskHeaveFloe` / flat-disk anchors), not the nested legacy copy.
2. Measure freeboard from a time-integrated settling of the production floe (as `DEM-ICE-FLOE-ARCHIMEDES-SWEEP` does) instead of bisecting the same closed-form law used as the reference; report the force residual and dt-sensitivity.
3. Either drop `n_particles` from `case.json` or implement it; fix the per-particle cluster (volume deficit 37%) so the DEM device itself meets the 5% gate.
4. Remove the "0% error validates the buoyancy implementation" claim.
5. Correct the reference locator (Faltinsen title/chapter; ISO 19906 clause) or cite a verifiable open source.

### Artifacts
- `benchmarks/DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP/audit.json` (machine-readable verdict; copy alongside round-1 files at `TensorDEM/benchmarks/DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP/audit.json`)
- `docs/m35581/independent_check.py`, `docs/m35581/independent_check.json`
- `docs/m35581/freeboard_audit.png`
- `docs/m35581/audit_report.md`
