"""Full-chain pytest for ice-ridge keel freeze-bond time evolution model.

Covers the integration of :mod:`tensordem.ridge_freeze_bond_aging` into
:mod:`tensordem.ridge_dem` and validates the four acceptance criteria:

(a) ``sigma_b(t)`` → 0 as ``t`` → 0, ``sigma_b(t)`` → ``sigma_b,inf`` as ``t`` → ∞ (monotonic).
(b) ``sigma_b,inf`` vs Ettema & Schaefer (1986) experimental data error < 20 %.
(c) ``R_keel(t)`` increases monotonically with ``t``; at ``t = 0`` it degrades to
    the unbonded (bond-free) keel resistance.
(d) Full chain pytest with ``t = 0`` degradation test and salinity (``S``) dependence test.
"""
from __future__ import annotations

import math
import numpy as np
import pytest
import torch

from tensordem.ridge_dem import (
    RidgeAssembly,
    RidgeKeel,
    RidgeMaterial,
    SaturationFreezeBondModel,
    KeelAgingResistance,
    update_bond_strengths_from_age,
    compute_keel_resistance_evolution,
    generate_keel_assembly,
    FREEZING_POINT_K,
)
from tensordem.ridge_freeze_bond_aging import REFERENCE_DATA, validate_against_ettema_schaefer


# ---------------------------------------------------------------------------
# (a) sigma_b(t) limits and monotonicity
# ---------------------------------------------------------------------------
class TestSigmaBTimeseries:
    """Criterion (a): sigma_b(t) → 0 at t→0, → sigma_b,inf at t→∞, monotonic."""

    def test_zero_age_zero_strength(self):
        """At age=0, bond strength must be exactly 0."""
        model = SaturationFreezeBondModel()
        sigma_n = 1000.0
        assert model.shear_strength(0.0, sigma_n) == 0.0
        assert model.tensile_strength(0.0, sigma_n) == 0.0

    def test_large_age_asymptotic(self):
        """At very large age, strength must be within 0.1 % of asymptote."""
        model = SaturationFreezeBondModel()
        sigma_n = 1000.0
        large_age = 100.0 * model.consolidation_time_s
        sigma_inf = model.asymptotic_shear_strength(sigma_n)
        sigma = model.shear_strength(large_age, sigma_n)
        assert abs(sigma - sigma_inf) / sigma_inf < 1e-3

    def test_monotonic_increase(self):
        """sigma_b(t) must be monotonically non-decreasing with age."""
        model = SaturationFreezeBondModel()
        sigma_n = 1000.0
        ages = np.linspace(0.0, 10.0 * model.consolidation_time_s, 200)
        sigmas = model.shear_strength(ages, sigma_n)
        assert np.all(np.diff(sigmas) >= -1e-12)  # numerical tolerance

    def test_tensor_age_input(self):
        """Must handle torch.Tensor age input."""
        model = SaturationFreezeBondModel()
        sigma_n = 1000.0
        ages = torch.tensor([0.0, 1e4, 1e5, 1e6], dtype=torch.float64)
        sigmas = model.shear_strength(ages, sigma_n)
        assert sigmas.shape == ages.shape
        assert sigmas[0] == 0.0
        assert sigmas[-1] > 0.99 * model.asymptotic_shear_strength(sigma_n)


# ---------------------------------------------------------------------------
# (b) sigma_b,inf vs Ettema & Schaefer (1986) error < 20 %
# ---------------------------------------------------------------------------
class TestEttemaSchaeferValidation:
    """Criterion (b): asymptotic bond strength vs E&S (1986) data."""

    def test_all_holdout_pass_20pct(self):
        """All holdout data must pass the 20 % relative-error gate."""
        result = validate_against_ettema_schaefer(tolerance=0.20)
        holdout = [r for r in result["rows"] if r["role"] == "holdout"]
        for row in holdout:
            assert row["pass"], (
                f"Holdout {row['key']} failed: measured={row['measured']:.2f}, "
                f"predicted={row['predicted']:.2f}, rel_error={row['rel_error']:.4f}"
            )
        assert result["all_pass"], f"Not all holdouts passed: {result['n_pass']}/{result['n_data']}"

    def test_max_holdout_error_below_20pct(self):
        """Maximum holdout relative error must be < 20 %."""
        result = validate_against_ettema_schaefer(tolerance=0.20)
        assert result["max_holdout_rel_error"] < 0.20


# ---------------------------------------------------------------------------
# (c) R_keel(t) monotonicity and t=0 degeneration
# ---------------------------------------------------------------------------
class TestKeelResistanceEvolution:
    """Criterion (c): R_keel(t) monotonic, t=0 → unbonded resistance."""

    def test_resistance_monotonic(self):
        """R_keel(t) must increase monotonically with age."""
        ridge = KeelAgingResistance(keel_depth_m=10.0, porosity=0.30)
        model = SaturationFreezeBondModel()
        ages = np.linspace(0.0, 10.0 * model.consolidation_time_s, 100)
        series = ridge.series(model, ages)
        total = series["total_N_per_m"]
        assert np.all(np.diff(total) >= -1e-9)

    def test_t0_degeneration(self):
        """At t=0, R_keel must equal the unbonded (friction-only) resistance."""
        ridge = KeelAgingResistance(keel_depth_m=10.0, porosity=0.30)
        model = SaturationFreezeBondModel()
        ages = np.array([0.0])
        series = ridge.series(model, ages)
        R_at_0 = series["total_N_per_m"][0]
        R_degen = ridge.degenerate_resistance_N_per_m()
        rel_err = abs(R_at_0 - R_degen) / max(R_degen, 1e-12)
        assert rel_err < 1e-9, f"t=0 degeneration failed: rel_err={rel_err}"

    def test_summary_diagnostics(self):
        """KeelAgingResistance.summary() must report monotonicity and degeneration."""
        ridge = KeelAgingResistance(keel_depth_m=10.0, porosity=0.30)
        model = SaturationFreezeBondModel()
        ages = np.linspace(0.0, 5.0 * model.consolidation_time_s, 50)
        summary = ridge.summary(model, ages)
        assert summary["monotone_increasing"] is True
        assert summary["t0_degeneration_rel_error"] < 1e-9


# ---------------------------------------------------------------------------
# (d) Full chain: DEM integration, t=0 degradation, S-dependence
# ---------------------------------------------------------------------------
class TestFullChainIntegration:
    """Criterion (d): DEM integration, t=0 degradation, salinity dependence."""

    def test_dem_bond_update_at_t0(self):
        """update_bond_strengths_from_age must set bond strengths to 0 at t=0."""
        material = RidgeMaterial(bond_tensile_strength=50e3, bond_shear_strength=100e3)
        keel = RidgeKeel(keel_depth=10.0, keel_width=20.0, porosity=0.30)
        result = generate_keel_assembly(keel, material)
        assembly = result["assembly"]
        model = SaturationFreezeBondModel()
        
        update_bond_strengths_from_age(assembly, model, age_s=0.0)
        assert assembly.bond_tensile_strength == 0.0
        assert assembly.bond_shear_strength == 0.0

    def test_dem_bond_update_at_large_age(self):
        """At large age, DEM bond strengths must approach model asymptote."""
        material = RidgeMaterial(bond_tensile_strength=50e3, bond_shear_strength=100e3)
        keel = RidgeKeel(keel_depth=10.0, keel_width=20.0, porosity=0.30)
        result = generate_keel_assembly(keel, material)
        assembly = result["assembly"]
        model = SaturationFreezeBondModel()
        large_age = 100.0 * model.consolidation_time_s
        
        update_bond_strengths_from_age(assembly, model, age_s=large_age)
        sigma_inf = model.tensile_strength(large_age, 1000.0)
        assert abs(assembly.bond_tensile_strength - sigma_inf) / max(sigma_inf, 1e-12) < 0.01

    def test_salinity_dependence(self):
        """Bond strength must decrease with increasing salinity S."""
        model = SaturationFreezeBondModel()
        sigma_n = 1000.0
        ages = np.array([1e5, 1e6])
        sigmas = []
        for S in [0.0, 3.0, 6.0, 12.5]:
            s = model.shear_strength(ages, sigma_n, salinity_percent=S)
            sigmas.append(s[-1])  # asymptotic value
        # Monotonically decreasing with S
        for i in range(len(sigmas) - 1):
            assert sigmas[i] > sigmas[i + 1], f"S={S}: sigma should decrease"

    def test_temperature_dependence_asymptote(self):
        """Asymptotic bond strength must increase with undercooling (dT)."""
        model = SaturationFreezeBondModel()
        sigma_n = 1000.0
        temps = [270.0, 265.0, 260.0, 255.0]  # increasing dT
        sigmas_inf = []
        for T in temps:
            s_inf = model.asymptotic_shear_strength(sigma_n, temperature_K=T)
            sigmas_inf.append(s_inf)
        for i in range(len(sigmas_inf) - 1):
            assert sigmas_inf[i] < sigmas_inf[i + 1], f"T={T}: sigma_inf should increase with dT"

    def test_compute_keel_resistance_evolution_integration(self):
        """compute_keel_resistance_evolution must return correct series."""
        ridge = KeelAgingResistance(keel_depth_m=10.0, porosity=0.30)
        model = SaturationFreezeBondModel()
        ages = np.linspace(0.0, 5.0 * model.consolidation_time_s, 50)
        series = compute_keel_resistance_evolution(ridge, model, ages)
        assert "total_N_per_m" in series
        assert len(series["total_N_per_m"]) == 50
        assert np.all(np.diff(series["total_N_per_m"]) >= -1e-9)
