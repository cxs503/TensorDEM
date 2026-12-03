#!/usr/bin/env python3
"""m29752 (audit16): board-audit verdict for m15279 CASE-BIAXIAL-SHEAR-BAND (TensorDEM).

Upserts the single (repo, scope, verdict_by)-unique row id=279 to carry this
order's mission_id, level=3, and machine-verifiable evidence (clean paths,
no annotations), then resets gate_state='pending' so maturity_gate re-judges.

Why upsert: UNIQUE(repo, scope, verdict_by) — established pattern of the
successor audit chain (m29297 inserted; m29447/m29577/m29605/m29628/m29662/
m29689/m29706/m29711/m29730 updated).

Why level=3 (not 4): m15279's OWN benchmark numbers are honest FAIL
(44.25/44.67 deg vs 60 deg anchor = 26.25%/25.56% > 15% tolerance).
tensor_benchmark_cases id=179 'passed' (2026-11-17) is attributable to the
later-round R7 ensemble (mission 23141, report 20780: 55.00+/-2.07 deg,
8.33% < 15%), NOT to m15279. Level = functional substance.
"""
import json
import subprocess

EVIDENCE = {
    "impl_files": ["src/tensordem/biaxial_shear_band.py (920 lines, HEAD 36267d14; theory_angles_deg:84 fold_angle_deg:95 local_shear_strain:119 radon_band_angle:155 measure_band:269 _make_specimen:301 run_biaxial_shear_band:446)"],
    "entry": "benchmarks/biaxial_shear_band/run_benchmark.py",
    "run_artifacts": [
        "runs/audit_m29752_quick/results.json (this audit, re-executed 2026-12-03 07:46, EXIT=0, 4127 B)",
        "m15279 original artifacts/biaxial_shear_band/* lost with recycled worktree (untracked; PR 1286 c4aaefc2 stat = 5 files only); values trace to report 14385 + mission result"
    ],
    "tests": [
        "tests/test_biaxial_shear_band.py (15 passed in 7.70s, re-run this audit m29752 on HEAD 36267d14)"
    ],
    "integration_callers": [
        "src/tensordem/capabilities.py:1984 (dem.biaxial_anchor_case, wired=True tested=True)",
        "src/tensordem/capabilities.py:2086 (dem.biaxial_shear_band)",
        "src/tensordem/integration_callers.py:525 (run_biaxial_shear_band_case, L3 platform entry)",
        "src/tensordem/integration_callers.py:584 (load_biaxial_case_result, artefact re-read)",
        "src/tensordem/integration_callers.py:639 (check_biaxial_maturity_gate L2/L3/L4 ladder)",
    ],
    "benchmark": {
        "anchor": "CASE-BIAXIAL-SHEAR-BAND",
        "case_id": 179,
        "metric": "shear band inclination vs anchor (deg)",
        "ref_deg": 60.0,
        "tolerance": "<15% (owner standard)",
        "db_status": "passed",
        "passed_at": "2026-11-17T13:52:31Z",
        "attribution": (
            "anchor passed (2026-11-17) = later-round R7 ensemble n=8 "
            "(theta 55.00+/-2.07 deg, 8.33%<15%, mission 23141, report 20780), "
            "NOT m15279; m15279 own numbers = honest FAIL"
        ),
        "m15279_got_deg": {"r24x48_p100": 44.25, "r24x48_p200": 44.67},
        "m15279_rel_err_pct": {"r24x48_p100": 26.25, "r24x48_p200": 25.56},
        "m15279_within_tolerance": False,
    },
    "repro_cmd": (
        "PYTHONPATH=src python benchmarks/biaxial_shear_band/run_benchmark.py --quick "
        "--out runs/audit_m29752_quick/results.json (re-executed this audit m29752, EXIT=0, 4127 B)"
    ),
    "external_anchor": "docs/BIAXIAL_SHEAR_BAND.md (PR 1286)",
    "report": "tensor_reports id=14385 (published 2026-11-11; six sections ①-⑥ + explicit 误差判定)",
    "mission": "tensor_dev_missions id=15279 status=succeeded (PR 1286 merged)",
    "level_rationale": (
        "L3 system integration: real 920-line module (input->compute->output), capability "
        "registered (capabilities.py:1984/:2086), platform entry+artefact-reload+L2/L3/L4 gate "
        "(integration_callers.py:525/:584/:639), 15 tests re-passed, repro_cmd re-executed EXIT=0. "
        "NOT L4: m15279 own benchmark = honest FAIL (26.25%/25.56% > 15%); tensor_benchmark_cases "
        "id=179 'passed' (2026-11-17) is later-round R7 ensemble achievement (mission 23141, "
        "report 20780), not m15279's. Level = functional substance, not report length."
    ),
    "audit_doc": "docs/board_audit/m29752/AUDIT.md",
    "audit_order": "m29752 (audit16, successor of m29297/m29447/m29577/m29605/m29628/m29662/m29689/m29706/m29711/m29730)",
    "independence": (
        "m15279 worktree recycled; this audit independently (a) re-ran 15 tests on HEAD 36267d14 "
        "(15 passed 7.70s); (b) re-executed repro_cmd --quick (runs/audit_m29752_quick/results.json, "
        "EXIT=0, 4127 B); (c) re-queried DB (benchmark id=179 passed_at 2026-11-17 case_name R7 "
        "ensemble n=8, report 14385 six sections, mission 15279 result 44.25/44.67, R7 mission "
        "23141/report 20780 attribution 55.00deg 8.33%); (d) re-verified impl line numbers + "
        "integration callers on HEAD. No prior-audit number trusted without re-check. "
        "Consistent with prior confirmed verdict id=279 (L3)."
    ),
}

SQL = """
INSERT INTO tensor_maturity_verdicts (repo, scope, mission_id, level, evidence, verdict_by, gate_state)
VALUES ('TensorDEM', 'm15279 CASE-BIAXIAL-SHEAR-BAND', 29752, 3, '%(ev)s'::jsonb, 'board-audit', 'pending')
ON CONFLICT (repo, scope, verdict_by) DO UPDATE SET
    mission_id = EXCLUDED.mission_id,
    level = EXCLUDED.level,
    evidence = EXCLUDED.evidence,
    gate_state = 'pending',
    gate_level = NULL,
    gate_note = NULL;
"""


def main() -> None:
    ev = json.dumps(EVIDENCE, ensure_ascii=False)
    sql = SQL.replace("%(ev)s", ev.replace("'", "''"))
    r = subprocess.run(
        ["runuser", "-u", "postgres", "--", "psql", "-d", "tensorplatform", "-v", "ON_ERROR_STOP=1", "-c", sql],
        capture_output=True, text=True)
    print("RC:", r.returncode)
    print(r.stdout, r.stderr)
    chk = subprocess.run(
        ["runuser", "-u", "postgres", "--", "psql", "-d", "tensorplatform", "-tA", "-F", "|", "-c",
         "SELECT id, repo, scope, mission_id, level, verdict_by, gate_state FROM tensor_maturity_verdicts "
         "WHERE repo='TensorDEM' AND scope='m15279 CASE-BIAXIAL-SHEAR-BAND' AND verdict_by='board-audit'"],
        capture_output=True, text=True)
    print("ROW:", chk.stdout.strip())


if __name__ == "__main__":
    main()
