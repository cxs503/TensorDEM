# Board audit — m15279 · CASE-BIAXIAL-SHEAR-BAND (TensorDEM)

- **Audit mission**: m29577 (this order), verdict_by `board-audit`, repo TensorDEM.
- **Under audit**: mission m15279 (`tensor_dev_missions` id 15279, task_key `case-biaxial-shear-band-r2`,
  status `succeeded`, finished 2026-11-11 21:58:01Z, report `tensor_reports` id **14385**, PR **1286** merged).
- **Order type**: 交差核验单 (cross-audit verification of a closed task-board entry) — **not a redo**.
- **Independence limits**: the m15279 worktree `/root/tp-agent/work/m15279` was **recycled** (does not exist),
  so the original full-run artefacts (`results.json`, `shear_band.png`, `final_field.npz`) are **not**
  re-inspectable on disk. I verified against (a) the merged `main` of the TensorDEM repo, (b) the DB records
  (`tensor_dev_missions.result`, `tensor_reports`, `tensor_benchmark_cases`), and (c) an independent `--quick`
  smoke re-run of the shipped repro command. The full 4-config benchmark was **not** re-run (>10 min heavy run;
  the `--quick` smoke is the executable-path check, per the standing audit convention).

## Scope and checks performed (all re-executed by this order, 2026-12-02)

| # | Check | Method | Verdict |
|---|---|---|---|
| C1 | impl_files real (not MOCK/STUB) | `src/tensordem/biaxial_shear_band.py` on main (920 lines, merged via **PR 1286**): `local_shear_strain:119`, `radon_band_angle:155`, `measure_band:269`, `_make_specimen:301`, `run_biaxial_shear_band:446` | **real** — full input→compute→output pipeline on `RidgeAssembly`/`RidgeMaterial` |
| C2 | benchmark judge (唯一裁判) | `SELECT case_name,metric,tolerance FROM tensor_benchmark_cases WHERE anchor_slug='CASE-BIAXIAL-SHEAR-BAND'` → **id=179**, metric `shear band inclination vs anchor (deg)`, tolerance `<15% (owner standard)`, ref 60° (Desrues & Viggiani 2004 midpoint) | **m15279 own got = FAIL**: got 44.25°/44.67° vs ref 60° → **26.3%/25.6% > 15%** (honest FAIL, correctly reported). The row's `passed` status (2026-11-17) is **not** m15279's — its `case_name` says “(R7 ensemble, n=8)” (θ=55.00°±2.07°, 8.33%<15%), i.e. later rounds R7/R10 |
| C3 | tests | `PYTHONPATH=src python3 -m pytest tests/test_biaxial_shear_band.py -q` on main | **15 passed** in 5.94s (synthetic-band recovery 0/15/35/45/52/60/70/85° ≤1°, conjugate-pair, uniform-shear removal, tanh layer, unit smoke) |
| C4 | repro_cmd executable | `PYTHONPATH=src python3 benchmarks/biaxial_shear_band/run_benchmark.py --quick --out /tmp/audit_m29577_quick.json` | **executable** — EXIT=0, wrote JSON (quick smoke: 1 run, `phi_deg=35.85`, `psi_deg=71.81`; θ=NaN is the reduced-smoke expected behaviour) |
| C5 | report six sections | `tensor_reports` id=14385 markdown (22.8 KB) | ①–⑥ **all present** (案例/方法/参数/对照/收敛/失败模式), explicit “26.3%/25.6%, 不<3%, 不<15% → 判据未达标”, honest FAIL |
| C6 | integration | `src/tensordem/capabilities.py:2086-2100` (`dem.biaxial_shear_band`), `src/tensordem/integration_callers.py:520-710` (`run_biaxial_shear_band_case` + CLI) | **integrated** into main solver + capability registry |
| C7 | run_artifacts | `tensor_dev_missions.result.on_disk_changes` lists `artifacts/biaxial_shear_band/{results.json,shear_band.png,final_field.npz}` | **existed at finish, then worktree recycled** — not on `main` per discipline (artefacts are gate-filtered); audit regenerated `/tmp/audit_m29577_quick.json` via C4 |

## Findings (severity-ranked)

### F1 — NOTE (attribution): the benchmark-case `passed` status is NOT m15279's result
`tensor_benchmark_cases` id=179 `passed_at=2026-11-17` is 6 days after m15279 finished (2026-11-11). Its
`case_name` (“…shear-band inclination at the resolved late window **(R7 ensemble, n=8)**”) and `ref_source`
(“independently re-verified in docs/CASE_BIAXIAL_SHEAR_BAND_R10.md”) both point at **R7/R10**, not m15279.
m15279's own full run is an **honest FAIL** (44.25°/44.67° vs 60°, 26.3%/25.6% > 15%). Any reading that
credits m15279 with the benchmark pass would be an over-claim; the mission's own report and result do **not**
make that claim (headline says “honest FAIL … 超 15% 容差”).

### F2 — NOTE (provenance): the R10 “independent re-verification” is `quoted`, not `verified`
The `ref_source` of the benchmark row says “independently re-verified in … R10.md (provenance=quoted)”.
R10 itself is explicit: the Desrues & Viggiani (2004) 55–60° band is **borrowed** (`provenance=quoted`,
“未逐页核原文”), and the R10 pass (8.33%<15%) is a **placement** of the R7-measured θ=55.00° into the
literature band plus a theory-window cross-check — **no DEM re-run, no original-paper page verification**.
This caps the *external-anchor* strength of the whole case at “quoted” (not “verified”), consistent with the
L3/L4 boundary (L4 requires a complete case + error analysis + reproducibility; the anchor provenance is a
documented limitation, not a blocker for L3).

### F3 — NOTE (artefact retention): original full-run artefacts are not on `main`
`artifacts/biaxial_shear_band/{results.json,shear_band.png,final_field.npz}` existed in the m15279 worktree at
finish (recorded in `on_disk_changes`) but the worktree was recycled and artefacts are gate-filtered from
`origin/main`. The shipped `repro_cmd` is executable (C4) and the tests are on `main` (C3), so the *code*
deliverable is reproducible; the *numeric* full-run artefact is only recoverable by re-running the benchmark
(>10 min, cluster queue). This is the standard platform artefact discipline, not an m15279 defect.

## Level determination (L0–L5)

| Level | Criterion | m15279 |
|---|---|---|
| L0 | documentation only | no — real code |
| L1 | math/unit verification | yes (synthetic-band recovery ≤1°, 15 tests) — but not the ceiling |
| L2 | independent functional implementation (input→compute→output) | **yes** — `run_biaxial_shear_band`/`measure_band`/`radon_band_angle` on `RidgeAssembly` |
| L3 | system integration (main solver / platform) | **yes** — PR 1286 merged, `capabilities.py` + `integration_callers.py` entries |
| L4 | benchmark verification (complete case + error analysis + reproducible) | **no for m15279** — its own benchmark is honest FAIL (26.3%/25.6% > 15%); the case's `passed` status is R7/R10, not this mission |
| L5 | scientific engineering result | no |

**Verdict: L3** — system integration with real, merged, test-backed code; **NOT L4** because the mission's own
benchmark result is an honest FAIL against the 15% tolerance (the later R7/R10 pass is a separate, subsequent
achievement and is not attributable to m15279). Consistent with the prior board verdict `tensor_maturity_verdicts`
id=279 (previously mission 29447, L3, same rationale); this order re-confirms L3 independently and re-points the
row at the current audit mission.

## Checks not run / unknown

- Full 4-config benchmark (16×32×2 + 24×48×2) **not re-run** — >10 min heavy compute; only the `--quick`
  smoke path was executed (C4). The m15279 full-run numbers (44.25/44.67) are taken from the mission's own
  recorded result and report, not independently re-derived.
- Original m15279 worktree artefacts **not re-inspectable** (worktree recycled) — existence is attested by
  `on_disk_changes`, not by direct file access.
- R7/R10 ensemble internals (θ=55.00°, n=8) **not re-audited here** — they are the subject of the *later*
  rounds' own audits; this order only needs to establish that they are **not** m15279's achievement.

## Disposition

**Approve with notes** — m15279 is correctly closed as `succeeded` with an **honest FAIL** benchmark and a
complete six-section report; the L3 verdict stands. No blocking correctness or security issue found. The notes
(F1–F3) are attribution/provenance/retention clarifications that do not change the level.
