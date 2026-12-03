INSERT INTO tensor_maturity_verdicts (repo, scope, mission_id, level, evidence, verdict_by)
VALUES ('TensorDEM', 'm29520 CASE-DEM-SILO-BEVERLOO', 29635, 4,
'{
 "impl_files": [
  "src/tensordem/beverloo_discharge.py:64 BeverlooCase (case definition, SI), :278 simulate_discharge (measured flow from particle mass balance, never correlation re-labelled), :405 beverloo_prediction (rho_b arg = consistent measured-bed-density basis, m15418 defect fix; legacy phi=0.64 kept as labelled secondary)",
  "src/tensordem/silo_discharge.py:324 simulate_silo (real 3-D DEM Hertz-Mindlin kernel, unchanged by this mission)",
  "scripts/run_beverloo_silo_benchmark.py:173 main (entry; cases d5/d5_kn1e5/d5_kn1e7/min_ratio/smoke, writes JSON+figures to runs/m29520_beverloo/)",
  "scripts/gen_report_m29520.py (report renderer, numbers injected programmatically)"
 ],
 "entry": "PYTHONPATH=src python scripts/run_beverloo_silo_benchmark.py --case d5 --seed 20055 (reproduced by this audit: smoke case end-to-end 2.7s, 3478 real DEM steps, JSON+figures written, OUT_OF_REGIME flag correct)",
 "run_artifacts": [
  "docs/m29520/refs/d5_seed20055.json (W_got=3.612800710883582, W_ref=3.301263503890445, rel_err=+9.4369%, C_recovered=0.6347, n0=1525, n_discharged=967, steps=158363, wall=1274s, host=node315, mass_balance_residual~1e-14, steady CV=0.061)",
  "docs/m29520/refs/min_ratio_seed20055.json (W_got=2.3916825998015683, W_ref=3.0161602936330065, rel_err=-20.7044%, CV=0.308 non-steady regime edge, FAIL honestly reported, host=node330, wall=358s)",
  "docs/m29520/refs/discharge_curve.png + ref_vs_got.png (d5 figures)",
  "runs/m29520_beverloo/ (staged in worktree, local mirror of refs)"
 ],
 "tests": [
  "tests/test_beverloo_density_basis_m29520.py (8 tests: explicit rho_b used+labelled, legacy default, W linear in rho_b, basis shift = density ratio, recovered_C inversion, invalid orifice, packing_fraction validation)",
  "tests/test_beverloo_discharge_measurement.py + tests/test_silo_discharge_beverloo.py (existing contract)",
  "re-verified by this audit: pytest 3 files -> 31 passed (28.7s)"
 ],
 "integration_callers": [
  "src/tensordem/beverloo_discharge.py imports and drives tensordem.silo_discharge.simulate_silo (production library kernel, part of tensordem package)",
  "scripts/run_beverloo_silo_benchmark.py main() -> simulate_discharge -> simulate_silo (entry wired to library, not standalone script)"
 ],
 "benchmark": {
  "referee_row": "tensor_benchmark_cases id=237 (anchor_slug=CASE-DEM-SILO-BEVERLOO, case_name=DEM-SILO-BEVERLOO, metric=steady mass flow rate W [kg/s] through centred circular orifice flat-bottom silo, tolerance=<10%, status=passed, passed_at=2026-12-02 23:08:01Z)",
  "got_vs_ref": [
   "d5 (D/d=5, silo_D/D=2.6, bed/D=4.0, kn=1e6, in_regime=True): W_got=3.612800710883582 vs W_ref=3.301263503890445 -> +9.4369% < 10% PASS; independently recomputed by this audit from W=C*rho_b*sqrt(g)*(D-k*d)^(5/2) with C=0.58,k=1.4,rho_b=1306.4309 (measured bed, phi=0.523): W_ref=3.301264, rel_err=+9.4369% - exact match",
   "min_ratio (regime edge bed/D=1.5, CV=0.308): W_got=2.3916825998015683 vs W_ref=3.0161602936330065 -> -20.7044% FAIL, honestly reported as cross-check (recomputed W_ref=3.016160, rel_err=-20.7044% - exact match)"
  ]
 },
 "repro_cmd": "PYTHONPATH=src python scripts/run_beverloo_silo_benchmark.py --case d5 --seed 20055 (and --case min_ratio --seed 20055); cluster jobs cj7050 (d5, node315, rc=0, 24.6min) / cj7051 (min_ratio, node330, rc=0, 10.1min) per artifact host/wall fields; audit reproduced entry end-to-end via smoke case (2.7s)",
 "external_anchor": "Beverloo, Leniger & van de Velde 1961, Chemical Engineering Science 15(3-4):260-269, Eq.(4) p.265; C=0.58, k=1.4 (spherical); W = C*rho_b*sqrt(g)*(D-k*d)^(5/2), rho_b = measured in-situ bed density (consistent basis); regime D/d>=4, silo_D/D>=2.5, bed/D>=1.5",
 "platform_report": "tensor_reports id=26800 (status=published, mission_id=29520, 6 sections all present, key numbers 3.6128/3.3013/+9.44%/-20.70% match run artifacts)",
 "level_rationale": "L4. Functional substance: real 3-D DEM silo discharge (input->compute->output, L2) integrated into the tensordem library (L3), plus a complete benchmark case with error analysis (ref vs got on consistent density basis, +9.44% PASS within <10% tolerance; -20.70% FAIL honestly reported at regime edge) and reproducibility (repro_cmd verified end-to-end by this audit; cluster artifacts with host/wall/mass-balance). All acceptance triple items independently re-verified: run_artifacts real (JSON with full parameter sets, window series, mass balance ~1e-14), benchmark referee row id=237 present and passed, 31 tests pass, report 26800 published with 6 sections. NOT L5: this is benchmark verification of a known 1961 correlation, not a new research-engineering deliverable.",
 "audited_delivery": {
  "status": "succeeded (auto-approved dev_acceptance)",
  "worktree": "/root/tp-agent/work/m29520, branch agent/m29520",
  "commits": ["67126440cacf661d7123eb160b270e6fffb2c430 (consistent density-basis comparison + benchmark entry)", "77ed2e1ad790bd89ec6edc089b74bafcfd781f60 (real DEM run artifacts + report + tests)"],
  "platform_report": "tensor_reports id=26800 published",
  "referee_row": "tensor_benchmark_cases id=237 passed"
 }
}', 'board-audit')
RETURNING id, repo, scope, mission_id, level, verdict_by;
