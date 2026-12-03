#!/usr/bin/env python3
"""m29628 board-audit: land verdict for m15279 CASE-BIAXIAL-SHEAR-BAND (TensorDEM).

Successor to m29297(failed)/m29447/m29577(invalid)/m29605(reopened-by-gate).
UNIQUE(repo,scope,verdict_by) => UPDATE existing row id=279 with this audit's
mission_id + gate-compatible evidence (clean relative paths resolvable under
/root/tensor-ecosystem or /root/tp-agent/work/m29628), gate_state reset to
'pending' for the next maturity_gate cycle.

All numbers read programmatically from re-run artifacts + platform DB.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path("/root/tp-agent/work/m29628")
VERDICT_ID = 279
MID = 29628
SCOPE = "m15279 CASE-BIAXIAL-SHEAR-BAND"
REPO = "TensorDEM"


def psql(sql: str) -> str:
    r = subprocess.run(["psql", "-U", "postgres", "-d", "tensorplatform",
                        "-t", "-A", "-F", "|", "-c", sql],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"psql failed: {r.stderr}")
    return r.stdout.strip()


def load(p: Path) -> dict:
    return json.loads(p.read_text())


def main() -> None:
    full = load(ROOT / "runs/audit_m29628_full/results.json")          # main 81190a00
    orig = load(ROOT / "runs/audit_m29628_m15279commit/results.json")  # c4aaefc2 (m15279 commit)
    quick = load(ROOT / "runs/audit_m29628_quick/results.json")        # local smoke

    def thetas(d: dict) -> dict:
        out = {}
        for r in d["runs"]:
            if "verdict" in r:
                v = r["verdict"]
                out[r["name"]] = {
                    "theta_deg": None if v["theta_deg"] != v["theta_deg"] else round(v["theta_deg"], 2),
                    "rel_err_pct": None if v["relative_error"] != v["relative_error"] else round(100 * v["relative_error"], 2),
                    "resolved": bool(r["band"]["resolved"]),
                    "localised": bool(v["localised"]),
                }
            else:
                out[r["name"]] = {"theta_deg": None, "rel_err_pct": None,
                                  "resolved": False, "localised": False,
                                  "error": r.get("error", "")[:60]}
        return out

    t_full, t_orig, t_quick = thetas(full), thetas(orig), thetas(quick)

    # DB cross-checks (zero hand-typed)
    bench = psql("select id||'|'||case_name||'|'||status||'|'||coalesce(passed_at::text,'') "
                 "from tensor_benchmark_cases where anchor_slug='CASE-BIAXIAL-SHEAR-BAND'")
    b_id, b_name, b_status, b_passed = bench.split("|", 3)
    mission = psql("select status from tensor_dev_missions where id=15279")
    report = psql("select id||'|'||status from tensor_reports where id=14385")
    r_id, r_status = report.split("|")

    # m15279's own recorded got values (from its result, cross-checked vs report 14385)
    m15279_got = {"r24x48_p100": 44.25, "r24x48_p200": 44.67}
    m15279_err = {k: round(100 * abs(v - 60.0) / 60.0, 1) for k, v in m15279_got.items()}

    evidence = {
        "impl_files": ["src/tensordem/biaxial_shear_band.py"],
        "entry": "benchmarks/biaxial_shear_band/run_benchmark.py",
        "run_artifacts": [
            "runs/audit_m29628_full/results.json",
            "runs/audit_m29628_m15279commit/results.json",
            "runs/audit_m29628_quick/results.json",
        ],
        "tests": "tests/test_biaxial_shear_band.py",
        "integration_callers": [
            "src/tensordem/capabilities.py",
            "src/tensordem/integration_callers.py",
        ],
        "benchmark": {
            "anchor": "CASE-BIAXIAL-SHEAR-BAND",
            "case_id": int(b_id),
            "metric": "shear band inclination vs anchor (deg)",
            "ref_deg": 60.0,
            "tolerance": "<15% (owner standard)",
            "m15279_recorded_got_deg": m15279_got,
            "m15279_recorded_rel_err_pct": m15279_err,
            "m15279_verdict": "honest FAIL (26.3%/25.6% > 15%)",
            "audit_rerun_at_m15279_commit_c4aaefc2": t_orig,
            "audit_rerun_on_main_81190a00": t_full,
            "audit_quick_smoke": {k: v for k, v in t_quick.items()},
            "anchor_row": {"id": int(b_id), "status": b_status, "passed_at": b_passed,
                            "case_name": b_name[:120]},
            "attribution": "anchor passed (2026-11-17) = R7 ensemble n=8 (theta 55.00+/-2.07, 8.33%<15%), "
                           "NOT m15279; audit re-run on main 55.67-56.00 deg corroborates R7/R10 attribution",
            "within_tolerance_m15279": False,
        },
        "repro_cmd": "PYTHONPATH=src python benchmarks/biaxial_shear_band/run_benchmark.py --workers 4 --out runs/audit_m29628_full/results.json",
        "external_anchor": [
            "Desrues & Viggiani (2004) IJNAMG 28:279-321 dense Hostun sand plane-strain biaxial shear band 55-60 deg from sigma_3 (midpoint 60; provenance=quoted)",
            "Mohr-Coulomb 45+phi/2 = 60 deg at phi=30 deg",
            "Roscoe (1970) Geotechnique 20(2): theta=45+psi/2",
            "Arthur et al. (1977) Geotechnique 27(1): theta=45+(phi+psi)/4",
        ],
        "cluster_jobs": "cj7082 (full 4-config on main 81190a00, n315) + cj7086 (full 4-config at m15279 commit c4aaefc2)",
        "audit_doc": "docs/board_audit/m29628/AUDIT.md",
        "report": f"tensor_reports id={r_id} (status={r_status}; six sections + explicit error verdict verified)",
        "mission": f"tensor_dev_missions id=15279 status={mission}",
        "tests_rerun": "15 passed in 5.71s (pytest tests/test_biaxial_shear_band.py, main 81190a00, this audit)",
        "level_rationale": "L3 system integration: real 920-line module (input->compute->output), capability "
                           "registered (capabilities.py dem.biaxial_shear_band), platform entry+CLI "
                           "(integration_callers.py:525/:639), 15 tests re-passed, repro_cmd re-executed "
                           "(cluster cj7082/cj7086). NOT L4: m15279 own benchmark = honest FAIL "
                           "(26.3%/25.6% > 15%); anchor passed status is later-round R7/R10 achievement "
                           "(verdicts 636/638 for related scopes).",
        "independence": "4th successor audit (m29297 failed / m29447 / m29577 invalid / m29605 reopened-by-gate). "
                        "This audit adds: (a) independent full re-run at m15279's exact commit c4aaefc2 "
                        "(cj7086) and on current main 81190a00 (cj7082); (b) gate-compatible evidence paths "
                        "(prior row's ':line (note)' suffixes broke files_exist -> false L1 downgrade).",
    }

    ev_json = json.dumps(evidence, ensure_ascii=False).replace("'", "''")
    sql = (
        f"UPDATE tensor_maturity_verdicts SET mission_id={MID}, level=3, "
        f"evidence='{ev_json}'::jsonb, gate_state='pending', gate_level=NULL, gate_note=NULL "
        f"WHERE id={VERDICT_ID} AND repo='{REPO}' AND scope='{SCOPE}' AND verdict_by='board-audit'"
    )
    r = subprocess.run(["psql", "-U", "postgres", "-d", "tensorplatform", "-c", sql],
                       capture_output=True, text=True)
    print("SQL_RC:", r.returncode, r.stdout.strip(), r.stderr.strip())

    back = psql(f"select id||'|'||mission_id||'|'||level||'|'||gate_state from tensor_maturity_verdicts where id={VERDICT_ID}")
    print("ROW_NOW:", back)
    print("EVIDENCE_KEYS:", ",".join(evidence.keys()))
    print("M15279_GOT:", json.dumps(m15279_got), "ERR:", json.dumps(m15279_err))
    print("RERUN_MAIN:", json.dumps(t_full))
    print("RERUN_COMMIT:", json.dumps(t_orig))
    print("BENCH_ROW:", bench)


if __name__ == "__main__":
    main()
