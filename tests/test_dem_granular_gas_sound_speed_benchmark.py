"""Fast smoke test for the DEM-GRANULAR-GAS-SOUND-SPEED benchmark runner.

Runs the benchmark with a tiny particle count / measurement window and checks
the internal consistency of the reported numbers (momentum-flux pressure
identities, the ideal-gas sound speed branch, conservation, verdict file).
"""
from __future__ import annotations

import importlib.util
import json
import math

import pytest


def _load_run_module():
    from pathlib import Path

    path = (Path(__file__).resolve().parents[1]
            / "benchmarks" / "DEM-GRANULAR-GAS-SOUND-SPEED" / "run.py")
    spec = importlib.util.spec_from_file_location("dem_granular_gas_sound_speed_run", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def smoke_results(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("granular_gas_bench")
    out = tmp / "results.json"
    verdict = tmp / "verdict.json"
    mod = _load_run_module()
    rc = mod.main([
        "--n", "200", "--phi", "0.0785", "--kn", "1e2",
        "--t-equil", "0.004", "--t-meas", "0.004",
        "--out", str(out), "--verdict-out", str(verdict), "--write-verdict",
    ])
    assert rc == 0
    return json.loads(out.read_text()), json.loads(verdict.read_text())


def test_kinetic_pressure_branch_gives_ideal_gas_sound_speed(smoke_results):
    res, _ = smoke_results
    ss = res["sound_speed"]
    pr = res["pressure"]
    # c_s = sqrt(2 P_kin / rho) is identically v_rms for P_kin = (1/2A) sum m v^2
    assert ss["c_s_kinetic_pressure_ms"] == pytest.approx(ss["v_rms_ms"], rel=1e-9)
    assert ss["rel_error_spec_quantity"] < 1e-3
    # P_kin = n k_B T with the measured temperature
    assert pr["P_kinetic_N_per_m"] == pytest.approx(pr["n_kBT_N_per_m"], rel=1e-9)
    # the reference value is the spec value sqrt(2 kB T / m) = 1.414214 m/s
    assert ss["c_s_reference_ideal_gas_ms"] == pytest.approx(math.sqrt(2.0), rel=1e-9)


def test_full_pressure_is_kinetic_plus_contact_and_exceeds_ideal(smoke_results):
    res, _ = smoke_results
    pr = res["pressure"]
    assert pr["P_total_N_per_m"] == pytest.approx(
        pr["P_kinetic_N_per_m"] + pr["P_contact_N_per_m"], rel=1e-12
    )
    assert res["geometry"]["contacts_mean"] > 0.0
    # dilute hard-disk gas: Z = 1 + O(phi), positive excess pressure
    assert pr["P_contact_N_per_m"] > 0.0
    assert pr["Z_contact_Z_minus_1"] > 0.0
    assert pr["Z_total"] > 1.0
    assert pr["Z_second_virial_1_plus_2phi"] == pytest.approx(
        1.0 + 2.0 * res["geometry"]["area_fraction_phi"], rel=1e-12
    )
    # total-pressure sound speed is above the ideal-gas one
    assert (res["sound_speed"]["c_s_total_pressure_ms"]
            > res["sound_speed"]["c_s_kinetic_pressure_ms"])


def test_energy_conservation_and_verdict_file(smoke_results):
    res, verdict = smoke_results
    cons = res["conservation"]
    # frictionless elastic disks must conserve kinetic energy (symplectic Euler
    # with dt = tc/44 leaves an O(1e-4) drift at kn = 1e2; it shrinks with dt)
    assert cons["kinetic_energy_rel_drift"] < 1e-3
    assert cons["temperature_rel_drift"] < 1e-3
    assert res["params"]["restitution"] == 1.0
    assert res["params"]["friction_mu"] == 0.0
    assert verdict["verdict"] == "PASS"
    assert verdict["verdict"] in ("PASS", "FAIL")
    assert verdict["headline"].startswith(verdict["verdict"])
    assert verdict["mission_id"] == 33406
    assert verdict["tolerance"] == 0.05
    assert verdict["ref"]["sound_speed_cs_ms"] == pytest.approx(math.sqrt(2.0), rel=1e-9)
    assert "finite_phi_finding" in verdict
