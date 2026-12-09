import json, subprocess

evidence = {
    "impl_files": [
        "benchmarks/plane_shear_mu_i/round11_kappa_control.py (LOST: was untracked '??', worktree /root/tp-agent/work/m18939 pruned; not on branch agent/m18939=c90b977a)",
        "benchmarks/plane_shear_mu_i/write_r11_doc.py (LOST: untracked, pruned)",
        "tests/test_round11_kappa_control.py (LOST: untracked, pruned)"
    ],
    "entry": "python3 benchmarks/plane_shear_mu_i/round11_kappa_control.py --assemble",
    "run_artifacts": [
        "benchmarks/plane_shear_mu_i/runs/round11/ (LOST: untracked, worktree pruned; on_disk_changes at result time only)"
    ],
    "tests": [
        "tests/test_round11_kappa_control.py => 7 passed (per result JSON; file now lost, not re-runnable)",
        "benchmarks/plane_shear_mu_i/test_plane_shear_mu_i.py => 5 passed, 2 skipped (pre-existing regression)"
    ],
    "integration_callers": [],
    "benchmark": "PARTIAL: mu(I) 2/4 points within +/-10% band (headline); tensor_benchmark_cases has 0 rows for anchor_slug=CASE-DEM-PLANE-SHEAR-MUIDI (no registered ref/tolerance); feature_ledger slug still status=open, mission_id empty, done_at null",
    "repro_cmd": "NOT EXECUTABLE: referenced files (round11_kappa_control.py, write_r11_doc.py, tests/test_round11_kappa_control.py) were never committed and the worktree was pruned; branch agent/m18939 points at main c90b977a without these files",
    "external_anchor": "da Cruz et al. 2005 Phys. Rev. E 72:021309; GDR MiDi 2004 Eur. Phys. J. E 14:341 DOI:10.1103/physreve.72.021309",
    "report": "MISSING: tensor_reports has 0 rows for mission_id=18939 (headline itself admits 'platform report POST failed')",
    "gate": "server_quality_audit gate_valid=false, key_present=false, gate_missing_warning=true; decision_note=auto-approve dev_acceptance only; fail_stage=budget_exhausted+forced_finish"
}

ev_json = json.dumps(evidence, ensure_ascii=False)
# escape single quotes for SQL
ev_sql = ev_json.replace("'", "''")

sql = f"""INSERT INTO tensor_maturity_verdicts (repo, scope, mission_id, level, evidence, verdict_by)
VALUES ('TensorDEM', 'm18939 CASE-DEM-PLANE-SHEAR-MUIDI', 29123, 2, '{ev_sql}', 'board-audit');"""

open("/tmp/verdict.sql", "w").write(sql)
print(sql[:400])
print("...")
r = subprocess.run(["psql", "-U", "postgres", "-d", "tensorplatform", "-c", sql],
                   capture_output=True, text=True)
print("RC", r.returncode)
print(r.stdout)
print(r.stderr)
