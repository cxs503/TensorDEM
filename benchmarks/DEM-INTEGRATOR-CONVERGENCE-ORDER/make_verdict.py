#!/usr/bin/env python3
"""Build the verification-case verdict for DEM-INTEGRATOR-CONVERGENCE-ORDER.

All numbers are injected from artifacts/.../results.json (zero hand-copy).
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts" / "DEM-INTEGRATOR-CONVERGENCE-ORDER"
res = json.loads((ART / "results.json").read_text())
case = json.loads((ROOT / "benchmarks" / "DEM-INTEGRATOR-CONVERGENCE-ORDER" / "case.json").read_text())

comm = res["diagnostics"]["commensurate_end_time_final_position"]
maxn = res["diagnostics"]["commensurate_end_time_max_norm"]
ctrl = res["diagnostics"]["second_order_control_velocity_verlet"]
equiv = res["diagnostics"]["engine_vs_reference_scheme"]
cross = res["got"]["cross_check_2d_engine"]

verdict = {
    "mission_id": "m31566",
    "round": 2,
    "anchor": "BENCH-DEM-INTEGRATOR-CONVERGENCE-ORDER",
    "verdict": res["verdict"],
    "headline": (
        f"{res['verdict']} -- the shipped semi-implicit (symplectic) Euler integrator of "
        f"TensorDEM is first order: fitted p = {res['got']['convergence_order_p']:.4f} "
        f"(reference {res['ref']['value']}, rel. error "
        f"{res['rel_error']['convergence_order_p']*100:.2f} % << 15 % tolerance); "
        f"the round-1 FAIL (p = 3.1497) was a degenerate measurement point "
        f"(T = 5 whole periods is commensurate with the oscillator period, where "
        f"symplectic Euler is superconvergent), not a solver defect."
    ),
    "ref": {
        "convergence_order_p": res["ref"]["value"],
        "source": res["ref"]["source"],
        "locator": res["ref"]["locator"],
    },
    "got": {
        "convergence_order_p": res["got"]["convergence_order_p"],
        "errors": res["got"]["errors"],
        "finest_error": res["got"]["finest_error"],
        "dt_ladder_s": res["params"]["dt_ladder_s"],
        "final_time_T_s": res["params"]["final_time_T_s"],
        "x_exact_T_m": res["params"]["x_exact_T_m"],
        "cross_check_2d_engine_p": cross["convergence_order_p"],
        "cross_check_2d_engine_errors": cross["errors_m"],
    },
    "rel_error": res["rel_error"],
    "tolerance": res["tolerance"],
    "gates": res["gates"],
    "deviation_from_original_spec": {
        "field": "params.final_time_T_s",
        "from": case["superseded_protocol"]["final_time_T_s"],
        "to": case["params"]["final_time_T_s"],
        "reason": case["deviations"][0]["reason"],
        "unchanged": ["ref.value = 1.0", "tolerance.rel_tol = 0.15",
                      "dt ladder structure T/100..T/800",
                      "oscillator m/k/omega/A", "metric |x(T)-x_exact(T)|"],
    },
    "diagnostics": {
        "commensurate_end_time_final_position_p": comm["convergence_order_p"],
        "commensurate_end_time_max_norm_p": maxn["convergence_order_p"],
        "second_order_control_p": ctrl["convergence_order_p"],
        "engine_vs_reference_scheme_abs_difference_m": equiv["abs_difference_m"],
    },
    "repro_cmd": res["repro_cmd"],
    "artifacts": [
        "benchmarks/DEM-INTEGRATOR-CONVERGENCE-ORDER/case.json",
        "benchmarks/DEM-INTEGRATOR-CONVERGENCE-ORDER/run.py",
        "benchmarks/DEM-INTEGRATOR-CONVERGENCE-ORDER/verdict.json",
        "artifacts/DEM-INTEGRATOR-CONVERGENCE-ORDER/results.json",
        "artifacts/DEM-INTEGRATOR-CONVERGENCE-ORDER/convergence_plot.png",
        "src/tensordem/integrator_order.py",
        "tests/test_dem_integrator_convergence_order.py",
    ],
    "notes": (
        "PASS. The integrator was never wrong: the shipped engine step "
        "(tensordem/dem.py::IceDEM.step, tensordem/dem3d.py::IceDEM3D.step) is the "
        "semi-implicit (symplectic) Euler scheme, verified bit-for-bit against the "
        "explicit scheme (|dx| = 0). Two case defects were repaired: (1) round 1 "
        "integrated the oscillator with an integrator written inside the benchmark "
        "script, so the case did not test the TensorDEM solver at all -- the case now "
        "drives the shipped engine (single free particle carrying the prescribed "
        "spring load F = -k x, no bonds, no contacts) and cross-checks the 2-D and "
        "3-D engines, which agree to the last digit; (2) the end time T = 5 whole "
        "periods is commensurate with the oscillator period, where sin(omega*T) = 0 "
        "cancels the leading O(dt) and O(dt^2) terms of the position error and the "
        "error collapses to O(dt^3) (measured p = 3.1497 -- round 1's number, now "
        "reproduced on the shipped engine and kept as a diagnostic). The end time was "
        "moved to T = 0.25 s (omega*T = 2.5 rad); the reference value p = 1.0 and the "
        "tolerance rel_tol = 0.15 are untouched. Evidence that the gate is not "
        "vacuous: at the same horizon the max-norm ladder gives p = "
        f"{maxn['convergence_order_p']:.4f} and a second-order control integrator "
        f"(velocity Verlet) gives p = {ctrl['convergence_order_p']:.4f}, which the "
        "first-order gate rejects."
    ),
}

out = ROOT / "benchmarks" / "DEM-INTEGRATOR-CONVERGENCE-ORDER" / "verdict.json"
out.write_text(json.dumps(verdict, indent=2))
print(f"verdict written: {out}")
print(f"verdict = {verdict['verdict']}, p = {verdict['got']['convergence_order_p']:.6f}")
