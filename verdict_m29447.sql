-- Board-audit verdict for m15279 (CASE-BIAXIAL-SHEAR-BAND, TensorDEM) — cross-audit verification order m29447
-- Level: L3 (system integration). NOT L4: m15279's own benchmark is honest FAIL (26.3%/25.6% > 15%);
--   the tensor_benchmark_cases id=179 'passed' (2026-11-17) is attributable to R7/R10, not m15279.
--
-- NOTE: (repo, scope, verdict_by) is UNIQUE; the row was first inserted by the failed audit4 (m29297,
--   which never called finish). This order (m29447, audit5) is the successor that completes the
--   cross-audit verification, so it UPDATES the single verdict row to carry this order's mission_id
--   and adds the independent audit doc pointer. Level stays L3 (independently re-confirmed).
UPDATE tensor_maturity_verdicts
SET mission_id = 29447,
    evidence = evidence::jsonb || '{"audit_doc": "docs/board_audit/m29447/AUDIT.md", "audit_order": "m29447 (audit5, successor of failed m29297)", "independence": "m15279 worktree recycled; verified against merged main (PR 1286), DB records, and independent --quick smoke re-run of repro_cmd"}'
WHERE repo = 'TensorDEM'
  AND scope = 'm15279 CASE-BIAXIAL-SHEAR-BAND'
  AND verdict_by = 'board-audit';
