"""Fast contract tests for the T1 multi-seed runner (no DEM simulation)."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("t1_run", HERE / "run.py")
assert SPEC and SPEC.loader
t1 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(t1)


def synthetic_raw(phi: float, z: float, seed: int = 1, n_samples: int = 64) -> dict:
    n = 100
    area = 1.0
    mass = 1e-6
    kT = 1e-6
    p_kin = n * kT / area
    p_c = p_kin * (z - 1.0)
    ke = n * kT
    return {
        "params": {
            "n_particles": n,
            "box_m": [1.0, 1.0],
            "mass_kg": mass,
            "k_B_T_J": kT,
            "area_fraction_phi": phi,
        },
        "initial": {"kinetic_energy_J": ke, "momentum_kg_m_per_s": [0.0, 0.0]},
        "trace": {
            "P_kinetic_N_per_m": [p_kin] * n_samples,
            "P_contact_N_per_m": [p_c] * n_samples,
            "kinetic_energy_J": [ke] * n_samples,
            "momentum_x_kg_m_per_s": [0.0] * n_samples,
            "momentum_y_kg_m_per_s": [0.0] * n_samples,
            "contacts": [0.0] * n_samples,
            "overlap_max_over_diameter": [0.0] * n_samples,
        },
        "seed": seed,
    }


def test_henderson_formula_and_low_density_limit() -> None:
    assert math.isclose(t1.henderson_z(0.0785), 1.178538355008127, rel_tol=1e-15)
    assert math.isclose(t1.henderson_z(1e-8), 1.0 + 2e-8, rel_tol=1e-14)


def test_independent_recompute_exact_synthetic_gas() -> None:
    phi = 0.0785
    z = t1.henderson_z(phi)
    got = t1.recompute_from_raw(synthetic_raw(phi, z))
    assert math.isclose(got["c_s_kinetic_pressure_ms"], math.sqrt(2.0), rel_tol=1e-15)
    assert math.isclose(got["Z_total"], z, rel_tol=1e-15)
    assert got["kinetic_energy_rel_drift"] < 1e-14
    assert got["momentum_final_rel_drift"] == 0.0
    assert got["momentum_max_rel_drift"] == 0.0


def test_block_bootstrap_indices_shape_and_range() -> None:
    idx = t1.moving_block_indices(np.random.default_rng(7), n=23, block_length=5,
                                  n_replicates=11)
    assert idx.shape == (11, 23)
    assert idx.min() >= 0
    assert idx.max() < 23


def test_constant_trace_has_zero_bootstrap_half_width() -> None:
    phi = 0.0785
    z = t1.henderson_z(phi)
    raws = [synthetic_raw(phi, z, seed=s) for s in range(5)]
    for raw in raws:
        raw["_recomputed"] = t1.recompute_from_raw(raw)
    boot = t1.bootstrap_ensemble(raws, n_replicates=32, block_length=8, seed=9)
    assert boot["c_s"]["ci95_half_width_absolute"] == 0.0
    assert boot["Z"]["ci95_half_width_absolute"] == 0.0
    assert math.isclose(boot["c_s"]["point_estimate"], math.sqrt(2.0), rel_tol=1e-15)
    assert math.isclose(boot["Z"]["point_estimate"], z, rel_tol=1e-15)
