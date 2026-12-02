#!/usr/bin/env python3
"""m29605 -- land the board-audit verdict for m15279 (TensorDEM, CASE-BIAXIAL-SHEAR-BAND).

Supersedes verdict id=279 (m29577, gate_state=invalid: "audit mission not
succeeded (failed)").  The unique constraint (repo, scope, verdict_by) forces
ON CONFLICT DO UPDATE, which also resets gate_state='pending' so the maturity
gate re-adjudicates confirmed / reopened.

Claimed level = 3 (L3 system integration).  L4 is refused: m15279's own
benchmark run is an honest FAIL (44.25 deg / 44.67 deg vs 60 deg anchor =
26.3 % / 25.6 % > 15 % tolerance); the anchor's passed status (2026-11-17) is
attributable to later rounds R7/R10, not to m15279.
"""
from __future__ import annotations

import json
import pathlib
import subprocess

HERE = pathlib.Path(__file__).resolve().parent          # docs/board_audit/m29605
ROOT = HERE.parents[2]
EV = json.loads(pathlib.Path("/tmp/verdict_evidence.json").read_text())

LEVEL = 3
SCOPE = "m15279 CASE-BIAXIAL-SHEAR-BAND"
MISSION_ID = 29605

payload = {"repo": "TensorDEM", "scope": SCOPE, "mission_id": MISSION_ID,
           "level": LEVEL, "verdict_by": "board-audit", "evidence": EV}
(HERE / "verdict_payload.json").write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n")

ev_sql = json.dumps(EV, ensure_ascii=False).replace("'", "''")
sql = f"""INSERT INTO tensor_maturity_verdicts (repo, scope, mission_id, level, evidence, verdict_by)
VALUES ('TensorDEM', '{SCOPE}', {MISSION_ID}, {LEVEL}, '{ev_sql}'::jsonb, 'board-audit')
ON CONFLICT (repo, scope, verdict_by) DO UPDATE
  SET level = EXCLUDED.level, mission_id = EXCLUDED.mission_id,
      evidence = EXCLUDED.evidence, created_at = now(), gate_state = 'pending'
RETURNING id, level, gate_state;
"""
(HERE / "insert_verdict.sql").write_text(sql + "\n")

out = subprocess.run(["psql", "-U", "postgres", "-d", "tensorplatform", "-c", sql],
                     capture_output=True, text=True)
print(out.stdout)
print(out.stderr, file=__import__("sys").stderr)
raise SystemExit(out.returncode)
