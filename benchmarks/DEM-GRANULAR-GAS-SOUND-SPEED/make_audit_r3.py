#!/usr/bin/env python3
"""m33431 R2 independent re-audit of DEM-GRANULAR-GAS-SOUND-SPEED.

Reads the FRESH re-run results (artifacts/...) and the ORIGINAL m33415
results (pre-rerun copies under /tmp/m33431_orig/), independently
recomputes the spec quantity and rel_error from raw pressures (does NOT
trust the rel_error fields in results.json), checks determinism, and
writes audit.json. Zero hand-copy.
"""
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BENCH = REPO / "benchmarks" / "DEM-GRANULAR-GAS-SOUND-SPEED"
ART = REPO / "artifacts" / "DEM-GRANULAR-GAS-SOUND-SPEED"
ORIG = Path("/tmp/m33431_orig")

REF_EXACT = math.sqrt(2.0)          # m/s, k_B T/m = 1 m^2/s^2, 2-D monatomic
REF_SPEC = 1.414                    # value as written in case.json
TOL = 0.05                          # spec rel_tol (frozen)


def load(p: Path) -> dict:
    return json.loads(Path(p).read_text())


def independent_cs(res: dict) -> dict:
    """Recompute c_s from raw P_kin and spec params, not from stored fields."""
    prm = res["params"]
    n = prm["n_particles"]
    m = prm["mass_kg"]
    kT = prm["k_B_T_J"]
    lx, ly = prm["box_m"]
    area = lx * ly
    rho = n * m / area
    p_kin = res["pressure"]["P_kinetic_N_per_m"]
    p_tot = res["pressure"]["P_total_N_per_m"]
    c_s_kin = math.sqrt(2.0 * p_kin / rho)
    c_s_tot = math.sqrt(2.0 * p_tot / rho)
    v_rms = math.sqrt(2.0 * kT / m)
    return {
        "rho_kg_per_m2": rho,
        "P_kin_N_per_m": p_kin,
        "P_total_N_per_m": p_tot,
        "c_s_kinetic_pressure_ms": c_s_kin,
        "c_s_total_pressure_ms": c_s_tot,
        "v_rms_ms": v_rms,
        "rel_error_vs_exact_sqrt2": abs(c_s_kin - REF_EXACT) / REF_EXACT,
        "rel_error_vs_spec_1p414": abs(c_s_kin - REF_SPEC) / REF_SPEC,
        "rel_error_total_vs_exact": abs(c_s_tot - REF_EXACT) / REF_EXACT,
    }


def main() -> None:
    fresh_p = load(ART / "results.json")
    fresh_d = load(ART / "results_dilute.json")
    orig_p = load(ORIG / "results.json")
    orig_d = load(ORIG / "results_dilute.json")

    ip = independent_cs(fresh_p)
    idl = independent_cs(fresh_d)

    # determinism: fresh vs original m33415 (same seed, same config)
    def det(a: dict, b: dict) -> dict:
        ka = a["sound_speed"]["c_s_kinetic_pressure_ms"]
        kb = b["sound_speed"]["c_s_kinetic_pressure_ms"]
        za = a["pressure"]["Z_total"]
        zb = b["pressure"]["Z_total"]
        return {
            "c_s_kin_rel_diff": abs(ka - kb) / kb,
            "Z_total_rel_diff": abs(za - zb) / zb,
            "bit_identical_c_s": ka == kb,
            "bit_identical_Z": za == zb,
        }

    det_p = det(fresh_p, orig_p)
    det_d = det(fresh_d, orig_d)

    ok_p = ip["rel_error_vs_exact_sqrt2"] <= TOL
    ok_d = idl["rel_error_vs_exact_sqrt2"] <= TOL
    verdict = "PASS" if (ok_p and ok_d) else "FAIL"

    audit = {
        "mission_id": 33431,
        "round": 2,
        "role": "independent re-audit (does not trust m33415 report)",
        "benchmark_code": "DEM-GRANULAR-GAS-SOUND-SPEED",
        "anchor": "BENCH-DEM-GRANULAR-GAS-SOUND-SPEED",
        "verdict": verdict,
        "rerun": {
            "primary": {
                "job": "cj13753",
                "repro_cmd": "python benchmarks/DEM-GRANULAR-GAS-SOUND-SPEED/run.py --n 1000 --phi 0.0785 --kn 1e3 --t-equil 1.0 --t-meas 0.25 --out artifacts/DEM-GRANULAR-GAS-SOUND-SPEED/results.json",
                "config_unchanged_vs_verdict_repro_cmd": True,
                "got": {
                    "c_s_kinetic_pressure_ms": ip["c_s_kinetic_pressure_ms"],
                    "c_s_total_pressure_ms": ip["c_s_total_pressure_ms"],
                    "v_rms_ms": ip["v_rms_ms"],
                    "P_kinetic_N_per_m": ip["P_kin_N_per_m"],
                    "P_total_N_per_m": ip["P_total_N_per_m"],
                    "Z_total": fresh_p["pressure"]["Z_total"],
                    "Z_total_stderr": fresh_p["pressure"]["Z_total_stderr"],
                    "Z_henderson_2d_hard_disk": fresh_p["pressure"]["Z_henderson_2d_hard_disk"],
                    "kinetic_energy_rel_drift": fresh_p["conservation"]["kinetic_energy_rel_drift"],
                    "momentum_norm": fresh_p["conservation"]["momentum_norm"],
                },
                "determinism_vs_m33415": det_p,
            },
            "dilute": {
                "job": "cj13754",
                "repro_cmd": "python benchmarks/DEM-GRANULAR-GAS-SOUND-SPEED/run.py --n 1000 --diameter 0.001 --kn 1e3 --t-equil 1.0 --t-meas 0.15 --out artifacts/DEM-GRANULAR-GAS-SOUND-SPEED/results_dilute.json",
                "config_unchanged_vs_verdict_repro_cmd": True,
                "got": {
                    "c_s_kinetic_pressure_ms": idl["c_s_kinetic_pressure_ms"],
                    "c_s_total_pressure_ms": idl["c_s_total_pressure_ms"],
                    "Z_total": fresh_d["pressure"]["Z_total"],
                    "Z_total_stderr": fresh_d["pressure"]["Z_total_stderr"],
                },
                "determinism_vs_m33415": det_d,
            },
        },
        "rel_error": {
            "primary_spec_quantity_vs_exact_sqrt2": ip["rel_error_vs_exact_sqrt2"],
            "primary_spec_quantity_vs_spec_1p414": ip["rel_error_vs_spec_1p414"],
            "primary_total_pressure_vs_exact_sqrt2": ip["rel_error_total_vs_exact"],
            "dilute_spec_quantity_vs_exact_sqrt2": idl["rel_error_vs_exact_sqrt2"],
            "dilute_total_pressure_vs_exact_sqrt2": idl["rel_error_total_vs_exact"],
            "tolerance": TOL,
            "note": "independently recomputed from raw P_kin/P_total and spec params (rho = n m / A); does not reuse rel_error fields of results.json",
        },
        "ref_check": (
            "Independently re-derived from kinetic theory (this audit, not the m33415 report): "
            "2-D monatomic ideal gas, equipartition <KE> = (d/2) k_B T = k_B T (d=2); "
            "v_rms = sqrt(2 k_B T/m); gamma = Cp/Cv = 1 + 2/d = 2; c_s = sqrt(gamma P/rho) = "
            "sqrt(gamma k_B T/m) with P = n k_B T, rho = n m => c_s = v_rms = sqrt(2 k_B T/m) = "
            "sqrt(2) = 1.4142135623730951 m/s for k_B T/m = 1 m^2/s^2. Sanity cross-check: the same "
            "formula gives gamma = 5/3 in 3-D (standard result). The spec value 1.414 is a truncation "
            "of sqrt(2) (rel diff 1.51e-4, negligible vs the 5 % tolerance). Source: standard "
            "kinetic theory of ideal gases (Landau-Lifshitz Fluid Mechanics, sound speed c_s^2 = "
            "gamma P/rho; 2-D hard-disk virial EOS per Henderson 1975 as implemented in run.py). "
            "Reference value CONFIRMED, no correction needed."
        ),
        "tamper_check": (
            "git diff origin/main..HEAD (branch agent/m33431 = origin/main + cherry-pick of m33415 "
            "R2 commit 10968eed): run.py diff is ONLY mission_id 33406->33415 (2 lines, cosmetic); "
            "test file diff is ONLY the matching mission_id assertion; case.json (ref value 1.414, "
            "rel_tol 0.05) UNCHANGED vs origin/main; C_S_REF_TOL = 0.05 in run.py unchanged; no "
            "hardcoding of 'got' anywhere (run.py computes all quantities from the live DEM "
            "trajectory: P_kin from velocities, P_contact from pressure_tensor momentum flux). "
            "History note: an earlier R1 (m33384) WAS fabricated and was caught by m33397 (FAIL); "
            "m33406 rebuilt the benchmark with real cluster runs; m33415 re-verified. This audit "
            "re-runs both cases fresh (cj13753/cj13754) and confirms determinism vs m33415."
        ),
        "evidence": [
            "artifacts/DEM-GRANULAR-GAS-SOUND-SPEED/results.json (fresh cj13753)",
            "artifacts/DEM-GRANULAR-GAS-SOUND-SPEED/results_dilute.json (fresh cj13754)",
            "/tmp/m33431_orig/results.json + results_dilute.json (m33415 originals, pre-rerun copies)",
            "git: origin/main..HEAD diff (tamper check)",
            "independent derivation script output (this audit, see report)",
        ],
    }

    out = BENCH / "audit.json"
    out.write_text(json.dumps(audit, indent=2) + "\n")
    print(f"wrote {out}")
    print(f"verdict={verdict}  primary rel_err(exact)={ip['rel_error_vs_exact_sqrt2']:.3e} "
          f"dilute rel_err(exact)={idl['rel_error_vs_exact_sqrt2']:.3e}")
    print(f"primary c_s={ip['c_s_kinetic_pressure_ms']:.9f}  Z={fresh_p['pressure']['Z_total']:.6f}")
    print(f"dilute  c_s={idl['c_s_kinetic_pressure_ms']:.9f}  Z={fresh_d['pressure']['Z_total']:.6f}")
    print(f"determinism primary: {det_p}")
    print(f"determinism dilute:  {det_d}")


if __name__ == "__main__":
    main()
