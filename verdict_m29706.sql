-- Board-audit verdict for m15279 (CASE-BIAXIAL-SHEAR-BAND, TensorDEM) — 7th successor audit m29706
-- Level: L3 (system integration). NOT L4: m15279's own benchmark is honest FAIL (26.25%/25.56% > 15%);
--   the tensor_benchmark_cases id=179 'passed' (2026-11-17) is attributable to later-round R7 ensemble,
--   NOT m15279.
--
-- NOTE: (repo, scope, verdict_by) is UNIQUE; the row (id=279) was first inserted by failed audit4
--   (m29297) and updated in place by successors m29447/m29662/m29689. This order (m29706, audit7)
--   independently re-verified on HEAD 8039fb83 and UPDATES the single verdict row to carry this
--   order's mission_id. Level stays L3 (independently re-confirmed; gate_state was 'reopened').
UPDATE tensor_maturity_verdicts
SET mission_id = 29706,
    level = 3,
    evidence = jsonb_build_object(
      'impl_files', ARRAY['src/tensordem/biaxial_shear_band.py (920 lines, HEAD 8039fb83; local_shear_strain:119 radon_band_angle:155 measure_band:269 _make_specimen:301 run_biaxial_shear_band:446)'],
      'entry', 'benchmarks/biaxial_shear_band/run_benchmark.py',
      'tests', 'tests/test_biaxial_shear_band.py: 15 passed in 5.71s (this audit, HEAD 8039fb83)',
      'run_artifacts', ARRAY['runs/audit_m29706_quick/results.json (this audit, re-executed 2026-12-03, EXIT=0, 4127 B)', 'm15279 original artifacts/biaxial_shear_band/* lost with recycled worktree (untracked); values trace to report 14385 + mission result'],
      'integration_callers', ARRAY['src/tensordem/capabilities.py:1984 (dem.biaxial_anchor_case, wired=True tested=True)', 'src/tensordem/integration_callers.py:525 (run_biaxial_shear_band_case, L3 integration point)', 'src/tensordem/integration_callers.py:584 (load_biaxial_case_result, artefact re-read)', 'src/tensordem/integration_callers.py:639 (check_biaxial_maturity_gate L2/L3/L4 ladder)'],
      'benchmark', jsonb_build_object(
        'anchor', 'CASE-BIAXIAL-SHEAR-BAND',
        'metric', 'shear band inclination vs anchor (deg)',
        'case_id', 179,
        'ref_deg', 60.0,
        'tolerance', '<15% (owner standard)',
        'db_status', 'passed',
        'passed_at', '2026-11-17T13:52:31Z',
        'attribution', 'anchor passed (2026-11-17) = later-round R7 ensemble n=8 (theta 55.00+/-2.07, 8.33%<15%), NOT m15279; m15279 own numbers = honest FAIL',
        'm15279_got_deg', jsonb_build_object('r24x48_p100', 44.25, 'r24x48_p200', 44.67),
        'm15279_rel_err_pct', jsonb_build_object('r24x48_p100', 26.25, 'r24x48_p200', 25.56),
        'm15279_within_tolerance', false
      ),
      'repro_cmd', 'PYTHONPATH=src python benchmarks/biaxial_shear_band/run_benchmark.py --quick --out runs/audit_m29706_quick/results.json (re-executed this audit, EXIT=0)',
      'external_anchor', ARRAY['Desrues & Viggiani (2004) IJNAMG 28:279-321 dense Hostun sand plane-strain biaxial shear band 55-60 deg from sigma_3 (midpoint 60; provenance=quoted)', 'Mohr-Coulomb 45+phi/2 = 60 deg at phi=30 deg', 'Roscoe (1970) Geotechnique 20(2): theta=45+psi/2', 'Arthur et al. (1977) Geotechnique 27(1): theta=45+(phi+psi)/4'],
      'report', 'tensor_reports id=14385 (published 2026-11-11; six sections ①-⑥ + explicit 误差判定)',
      'mission', 'tensor_dev_missions id=15279 status=succeeded (PR 1286 merged)',
      'level_rationale', 'L3 system integration: real 920-line module (input->compute->output), capability registered (capabilities.py:1984), platform entry+artefact-reload+L2/L3/L4 gate (integration_callers.py:525/:584/:639), 15 tests re-passed, repro_cmd re-executed EXIT=0. NOT L4: m15279 own benchmark = honest FAIL (26.25%/25.56% > 15%); anchor passed status is later-round R7/R10 achievement.',
      'audit_doc', 'docs/board_audit/m29706/AUDIT.md',
      'audit_order', 'm29706 (audit7, successor of m29297/m29447/m29577/m29605/m29628/m29662/m29689)',
      'independence', 'm15279 worktree recycled; this audit independently (a) re-ran 15 tests on HEAD 8039fb83; (b) re-executed repro_cmd --quick smoke (runs/audit_m29706_quick/results.json, EXIT=0); (c) re-queried DB (benchmark id=179, report 14385, mission 15279, prior verdict id=279); (d) re-verified main integration line numbers. No prior-audit self-reported number trusted without re-check.'
    )
WHERE repo = 'TensorDEM'
  AND scope = 'm15279 CASE-BIAXIAL-SHEAR-BAND'
  AND verdict_by = 'board-audit';
