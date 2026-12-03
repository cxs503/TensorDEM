# Board audit — m15279 · CASE-BIAXIAL-SHEAR-BAND (TensorDEM)

- **Audit mission**: m29662 (this order), verdict_by `board-audit`, repo TensorDEM.
- **Under audit**: mission m15279 (`tensor_dev_missions` id 15279, task key `case-biaxial-shear-band-r2`,
  status `succeeded`, finished 2026-11-11 21:58:01Z, report `tensor_reports` id **14385**).
- **Order type**: 交差核验单 (cross-audit verification of a closed task-board entry) — **not a redo**.
- **Successor chain**: m29297 (failed, no finish) → m29447 → m29577 (gate invalid) → m29605 (gate
  reopened/L1) → m29628 (gate-compatible evidence, gate **confirmed** L3) → **m29662 (this order)**.
  The verdict row `tensor_maturity_verdicts` id=279 is UNIQUE on `(repo, scope, verdict_by)`; this order
  **UPDATEs** it to carry this order's mission_id and adds this independent audit doc pointer. Level stays
  **L3** (independently re-confirmed).

## Independence limits

The m15279 worktree `/root/tp-agent/work/m15279` is **recycled** (does not exist on disk), so the original
full-run artefacts (`results.json`, `shear_band.png`, `final_field.npz`) are not re-inspectable directly.
This order verifies against (a) the merged `main` of the TensorDEM repo (this audit worktree = `origin/main`
`d5e1afc4`, the m29628 merge), (b) the platform DB records (`tensor_dev_missions`, `tensor_reports`,
`tensor_benchmark_cases`, `tensor_maturity_verdicts`), (c) the **dual-commit independent full re-runs** of the
predecessor m29628 audit (cluster cj7082 on main / cj7086 at m15279's exact commit `c4aaefc2`), and (d) this
order's own independent `--quick` repro smoke + 15-test re-run. The full 4-config benchmark is **not**
re-run by this order (it is a >10 min heavy run; the m29628 dual-commit full re-run already covers it and is
cited as the numeric evidence).

## Scope and checks performed

| # | Check | Method | Verdict |
|---|---|---|---|
| C1 | impl_files real (not MOCK/STUB) | `src/tensordem/biaxial_shear_band.py` (920 lines) on main: `local_shear_strain:119`, `radon_band_angle:155`, `measure_band:269`, `_make_specimen:301`, `run_biaxial_shear_band:446` — line numbers re-verified by grep | **real** — full input→compute→output pipeline on `RidgeAssembly`/`RidgeMaterial` |
| C2 | benchmark judge (唯一裁判) | `tensor_benchmark_cases` id=179, anchor `CASE-BIAXIAL-SHEAR-BAND`, metric `shear band inclination vs anchor (deg)`, tolerance `<15% (owner standard)`, status `passed` 2026-11-17 | **m15279 own got = FAIL**: got 44.25°/44.67° vs ref 60° → **26.3%/25.6% > 15%** (honest FAIL, correctly reported). The `passed` row's `case_name` explicitly says **“(R7 ensemble, n=8)”** (θ=55.00°±2.07°, 8.33%<15%) → **not m15279's achievement** |
| C3 | tests | `PYTHONPATH=src python3 -m pytest tests/test_biaxial_shear_band.py -q` on main | **15 passed in 6.17s** (this order's independent re-run; synthetic-band recovery 0/15/35/45/52/60/70/85° ≤1°, conjugate-pair, uniform-shear removal, tanh layer, unit smoke) |
| C4 | repro_cmd executable | `PYTHONPATH=src python3 benchmarks/biaxial_shear_band/run_benchmark.py --quick --workers 2 --out runs/audit_m29662_quick/results.json` | **executable** — EXIT=0, wrote `runs/audit_m29662_quick/results.json` (quick smoke: phi_deg=35.85, psi_deg=71.81, all_passed=false = expected reduced-smoke behaviour) |
| C5 | report six sections | `tensor_reports` id=14385 markdown (3347 chars) | ①–⑥ **all present** (案例/方法/结果/图/注意点/误差判定), explicit “26.3%/25.6% … FAIL” — honest FAIL |
| C6 | integration | `src/tensordem/capabilities.py:2086` (`dem.biaxial_shear_band`), `src/tensordem/integration_callers.py:525` (`run_biaxial_shear_band_case`), `:639` (`check_biaxial_maturity_gate`), `:700-710` (CLI `--biaxial-case`) | **integrated** into main solver + capability registry + platform CLI |
| C7 | run_artifacts | m15279 `result.on_disk_changes` lists `artifacts/biaxial_shear_band/{results.json,shear_band.png,final_field.npz}` as having existed at finish; **dual-commit full re-runs** of predecessor m29628: `runs/audit_m29628_full/results.json` (main) + `runs/audit_m29628_m15279commit/results.csv` (at `c4aaefc2`) | **existed at finish, then worktree recycled**; numeric evidence independently re-derived by m29628 (see C8) |

## Benchmark adjudication (唯一裁判 — dual-commit independent re-run)

| 配置 | m15279 记录 (report 14385) | 复算 @ m15279 commit `c4aaefc2` (cj7086) | 复算 @ main `d5e1afc4` (cj7082) |
|---|---|---|---|
| r16x32_p100 | unresolved | unresolved (NaN) | unresolved (NaN) |
| r16x32_p200 | unresolved | unresolved (NaN) | unresolved (NaN) |
| r24x48_p100 | 44.25° (26.3%) | **44.25° (26.25%)** | 56.00° (6.67%) |
| r24x48_p200 | 44.67° (25.6%) | **44.67° (25.56%)** | 55.67° (7.22%) |

**Adjudication**:
1. m15279's recorded values **reproduce exactly at its own commit** `c4aaefc2` (44.25°/44.67°, 16×32 both
   unresolved) — the honest FAIL is real and reproducible, not a recording error or single-run fluke.
2. On current main (9 missions of evolution after m15279, module 505→920 lines) the re-run gives
   55.67°/56.00° (6.67%/7.22% < 15% = PASS), inside the R7 ensemble 95% CI [53.57, 56.43] — the
   `tensor_benchmark_cases` id=179 `passed` (2026-11-17, R7 n=8) **attribution to later rounds is
   independently corroborated**.
3. Pre-declared drift rule: re-run@commit vs recorded value differ by 0.00° < 1° → judge on recorded value
   (FAIL stands).

## Level determination (L0–L5)

| Level | Criterion | m15279 |
|---|---|---799|
| L0 | documentation only | no — real code |
| L1 | math/unit verification | yes (synthetic-band recovery ≤1°, 15 tests) — but not the ceiling |
| L2 | independent functional implementation (input→compute→output) | **yes** — `run_biaxial_shear_band`/`measure_band`/`radon_band_angle` on `RidgeAssembly` |
| L3 | system integration (main solver / platform) | **yes** — PR 1286 merged (`c4aaefc2`), `capabilities.py` + `integration_callers.py` + CLI |
| L4 | benchmark verification (complete case + error analysis + reproducible) | **no for m15279** — its own benchmark is honest FAIL (26.3%/25.6% > 15%); the case's `passed` status is R7/R10, not this mission |
| L5 | scientific engineering result | no (external anchor provenance = quoted, not verified) |

**Verdict: L3** — system integration with real, merged, test-backed code; **NOT L4** because the mission's
own benchmark result is an honest FAIL against the 15% tolerance (the later R7/R10 pass is a separate,
subsequent achievement, independently adjudicated by verdicts 636/638 for those scopes).

## Checks not run / unknown

- Full 4-config benchmark **not re-run by this order** — the m29628 dual-commit full re-run (cj7082/cj7086)
  is cited as the numeric evidence; this order only re-ran the `--quick` smoke path (C4) and the 15 tests (C3).
- Original m15279 worktree artefacts **not re-inspectable** (worktree recycled) — existence attested by
  `on_disk_changes`, numeric values independently re-derived at the exact commit by m29628.
- R7/R10 ensemble internals (θ=55.00°, n=8) **not re-audited here** — they are the subject of the later
  rounds' own audits (verdicts 636/638); this order only establishes they are **not** m15279's achievement.

## Disposition

**Approve with notes** — m15279 is correctly closed as `succeeded` with an **honest FAIL** benchmark and a
complete six-section report; the **L3** verdict stands (gate already `confirmed` at level 3 by the m29628
round). No blocking correctness or security issue found. The notes (F1–F3 of the m29628 audit:
attribution/provenance/retention) are unchanged and do not alter the level.
