#!/usr/bin/env python3
"""m29869 (board-audit): verdict for m29456 CASE-DEM-RCP-PACKING-FRACTION.

Level 4: benchmark verification (complete case + error analysis + reproducible).
All evidence pointers verified present on origin/main (worktree m29869,
fetched 2026-12-03) and re-executed where feasible (make_benchmark 7/7,
66 tests, cluster cj7188 fresh re-run rc=0).

New scope row (m29456) - does not touch the m18143 row (id=1043,
reopened@L1); gate re-judges both independently.
"""
import json
import subprocess

EVIDENCE = json.load(open("/root/tp-agent/work/m29869/verdict_m29869.json"))

SQL = """
INSERT INTO tensor_maturity_verdicts (repo, scope, mission_id, level, evidence, verdict_by, gate_state)
VALUES ('TensorDEM', 'm29456 CASE-DEM-RCP-PACKING-FRACTION', 29869, 4, '%(ev)s'::jsonb, 'board-audit', 'pending')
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
        ["runuser", "-u", "postgres", "--", "psql", "-d", "tensorplatform",
         "-v", "ON_ERROR_STOP=1", "-c", sql],
        capture_output=True, text=True)
    print("RC:", r.returncode)
    print(r.stdout, r.stderr)
    chk = subprocess.run(
        ["runuser", "-u", "postgres", "--", "psql", "-d", "tensorplatform",
         "-tA", "-F", "|", "-c",
         "SELECT id, repo, scope, mission_id, level, verdict_by, gate_state "
         "FROM tensor_maturity_verdicts "
         "WHERE repo='TensorDEM' AND scope='m29456 CASE-DEM-RCP-PACKING-FRACTION' "
         "AND verdict_by='board-audit'"],
        capture_output=True, text=True)
    print("ROW:", chk.stdout.strip())


if __name__ == "__main__":
    main()
