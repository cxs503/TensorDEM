-- Board-audit verdict for m15279 (CASE-BIAXIAL-SHEAR-BAND, TensorDEM) — 交差核验单 m29577
-- Level: L3 (system integration). NOT L4: m15279's own benchmark is honest FAIL (26.3%/25.6% > 15%);
--   tensor_benchmark_cases id=179 'passed' (2026-11-17) is attributable to R7/R10, not m15279.
--
-- NOTE: (repo, scope, verdict_by) is UNIQUE; the row (id=279) was first inserted by failed audit4 (m29297)
--   and re-pointed by audit5 (m29447, which also never finished -> gate_state=invalid). This order (m29577)
--   is the current 交差核验单 that completes the cross-audit verification, so it UPDATES the single verdict
--   row to carry this order's mission_id and this order's independent evidence. Level stays L3
--   (independently re-confirmed 2026-12-02: 15 tests passed, --quick smoke EXIT=0, integration pointers verified).
UPDATE tensor_maturity_verdicts
SET mission_id = 29577,
    level = 3,
    evidence = evidence::jsonb || jsonb_build_object(
      'audit_doc', 'docs/board_audit/m29577/AUDIT.md',
      'audit_order', 'm29577 (交差核验单, successor of m29447 which never finished)',
      'independence', 'm15279 worktree recycled; verified against merged main (PR 1286), DB records, and independent --quick smoke re-run of repro_cmd (EXIT=0, /tmp/audit_m29577_quick.json)',
      'reverified_at', '2026-12-02T22:18Z'
    )
WHERE repo = 'TensorDEM'
  AND scope = 'm15279 CASE-BIAXIAL-SHEAR-BAND'
  AND verdict_by = 'board-audit';
