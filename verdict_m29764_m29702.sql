-- m29764 board-audit verdict for m29702 (CASE-DEM-PLANE-SHEAR-MUIDI)
-- Level 4: benchmark verification (complete case + error analysis + reproducible)
-- All evidence pointers verified present on origin/main (worktree m29764, commit 10e810e5)
INSERT INTO tensor_maturity_verdicts (repo, scope, mission_id, level, evidence, verdict_by)
VALUES (
  'TensorDEM',
  'm29702 CASE-DEM-PLANE-SHEAR-MUIDI',
  29764,
  4,
  '{
    "impl_files": [
      "benchmarks/plane_shear_mu_i/plane_shear_2d.py",
      "benchmarks/plane_shear_mu_i/run_case_m29454.py",
      "benchmarks/plane_shear_mu_i/reference_2d.py"
    ],
    "entry": "benchmarks/plane_shear_mu_i/run_case_m29454.py",
    "run_artifacts": [
      "benchmarks/plane_shear_mu_i/outputs/m29454/point_I0.03_s0.json",
      "benchmarks/plane_shear_mu_i/outputs/m29454/point_I0.03_s1.json",
      "benchmarks/plane_shear_mu_i/outputs/m29454/point_I0.1_s0.json",
      "benchmarks/plane_shear_mu_i/outputs/m29454/point_I0.1_s1.json",
      "benchmarks/plane_shear_mu_i/outputs/m29454/m29454_summary.json",
      "benchmarks/plane_shear_mu_i/outputs/m29454/m29454_tables.md",
      "benchmarks/plane_shear_mu_i/outputs/m29454/EVIDENCE_INDEX.md"
    ],
    "tests": [
      "benchmarks/plane_shear_mu_i/test_plane_shear_mu_i.py"
    ],
    "integration_callers": [
      "src/tensordem/brash_ice_rheology/mu_i.py:113 (from tensordem.mu_i_rheology import ServoShearCase, simulate_servo_shear)",
      "src/tensordem/capabilities.py (id=dem.mu_i_rheology, docstring cites the caller, updated by m29702 merge bc098c4f)"
    ],
    "benchmark": "tensor_benchmark_cases case_name=plane_shear_mu_i_quick metric=mu_bulk,phi_gap vs law tolerance=0.10 anchor_slug=CASE-DEM-PLANE-SHEAR-MUIDI; got (independently recomputed from point JSONs): mu err -4.2/-25.1/-25.7/-33.8 pct (1/4 in band), phi err +8.8/+12.2/+9.0/+10.8 pct (2/4 in band) - honest PARTIAL, device not at commanded (I,P) state (p_wall/P=0.39-0.57)",
    "repro_cmd": "python3 benchmarks/plane_shear_mu_i/run_case_m29454.py --I 0.03 0.10 --seeds 0 1 --skip-run (re-assembly from committed artifacts; audit m29764 re-ran it: reproduced all 8 error values byte-identical, git tree clean)",
    "external_anchor": "da Cruz et al. 2005 Phys. Rev. E 72:021309 Eqs.(13)-(14) (2-D disk, mu_p=0.4): mu=0.22+1.0*I (I<0.2), phi=0.81-0.30*I; GDR MiDi 2004 Eur. Phys. J. E 14:341",
    "report": "tensor_reports id=26937 (7 sections incl. error adjudication; 1 embedded figure)",
    "audit_notes": "m29702 merge bc098c4f committed only the capabilities.py docstring (2 files gate-filtered, incl. EVIDENCE_MACHINE.json claimed in report - not in repo, non-blocking since all underlying artifacts/impl/integration verified on origin/main); minor: run_case_m29454.py --skip-run crashes (relative_to ValueError) when --out-dir is outside the repo"
  }'::jsonb,
  'board-audit'
);
