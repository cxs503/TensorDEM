"""Shape-proxy scan for sub-particle contact radius c_R.

Mission m34388:破碎能力的形状代理与能量缺口清偿
================================================

This module performs a systematic scan of the ``contact_radius_fraction``
(c_R) parameter in the :class:`~tensordem.crushing.Fragmenter` class, which
controls the contact radius of child particles relative to their geometric
(mass-equivalent) radius.

Key questions
-------------
1. How does c_R affect bed porosity, crushing work, macroscopic crushing
   strength, and energy closure residuals?
2. Is the 1.38× surface energy gap due to ``geometric overestimation``
   (c_R < 1.0 underestimates contact area) or ``missing dissipation channel``
   (elastic wave radiation, friction, etc.)?

Method
------
- c_R ∈ {0.6, 0.8, 1.0} × d ∈ {1, 2, 4} mm → 9 cases
- Each case: 500 crushing replacements with fixed random seed
- 1D granular bed compression to measure porosity, crushing work, strength
- Energy audit to attribute the surface energy gap

Discriminating test for the energy gap
--------------------------------------
If the gap shrinks as c_R → 1.0, it is geometric overestimation.
If the gap converges to a constant, it is a missing dissipation channel.

Reference
---------
- Fragmenter.contact_radius_fraction: default 0.6
- WeibullStrength: d0=2mm, sigma0=5e5 Pa, m=3
- Gaudin-Schuhmann: n=0.8, k=8 fragments
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .crushing import (
    CrushingConfig,
    CrushingDEM,
    Fragmenter,
    MassMomentumLedger,
    Particle,
    WeibullStrength,
    fit_gaudin_schuhmann,
    nominal_particle_stress,
    sphere_mass,
    sphere_diameter,
)


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

#: Shape-proxy values to scan.
CR_VALUES: tuple[float, ...] = (0.6, 0.8, 1.0)

#: Particle diameters to scan [m].
DIAMETERS_MM: tuple[float, ...] = (1.0, 2.0, 4.0)
DIAMETERS_M: tuple[float, ...] = tuple(d * 1e-3 for d in DIAMETERS_MM)

#: Number of crushing replacements per case.
N_REPLACEMENTS: int = 500

#: Number of particles in the 1D bed.
BED_COUNT: int = 50

#: Platen velocity for bed compression [m/s].
PLATEN_VELOCITY: float = -0.05

#: Number of compression steps per bed case (base for 4mm particles).
BED_STEPS_BASE: int = 3000

def _compute_bed_steps(diameter_m: float, base_steps: int = BED_STEPS_BASE) -> int:
    """Compute appropriate number of steps for a given particle diameter.
    
    The time step scales as sqrt(d), so for smaller particles we need more steps
    to achieve the same platen displacement.
    """
    # Reference diameter is 4mm
    ref_d = 4e-3
    # Scale factor: steps ~ 1/dt ~ 1/sqrt(d)
    scale = (ref_d / diameter_m) ** 0.5
    return int(base_steps * scale)

#: Weibull material parameters.
MATERIAL = WeibullStrength(d0=2.0e-3, sigma0=5.0e5, m=3.0)

#: Surface energy [J/m^2].
GAMMA: float = 0.1

#: Fixed seed for reproducibility.
SEED: int = 42


# --------------------------------------------------------------------------
# Data structures
# --------------------------------------------------------------------------

@dataclass
class ShapeProxyResult:
    """Results from one (c_R, d) case."""

    c_R: float
    diameter_m: float
    diameter_mm: float
    seed: int

    # Replacement operator metrics
    n_replacements: int
    max_mass_residual: float
    max_momentum_residual: float

    # Bed metrics (from 1D compression)
    bed_initial_height_m: float
    bed_final_height_m: float
    bed_settlement_m: float
    bed_porosity: float
    bed_mean_diameter_m: float
    bed_min_diameter_m: float
    bed_max_diameter_m: float
    bed_crushing_events: int
    bed_max_stress_Pa: float
    bed_macroscopic_strength_Pa: float

    # Energy metrics
    energy_audit: dict[str, float]
    unfunded_surface_energy_J: float
    surface_energy_J: float
    released_elastic_energy_J: float

    # Fragment spectrum
    fragment_diameters_m: list[float]
    gs_fit: dict[str, float]

    # Second-generation metrics
    second_gen_events: int
    second_gen_fraction: float

    # Negative control
    negative_control_passed: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "c_R": self.c_R,
            "diameter_mm": self.diameter_mm,
            "diameter_m": self.diameter_m,
            "seed": self.seed,
            "n_replacements": self.n_replacements,
            "max_mass_residual": self.max_mass_residual,
            "max_momentum_residual": self.max_momentum_residual,
            "bed_initial_height_m": self.bed_initial_height_m,
            "bed_final_height_m": self.bed_final_height_m,
            "bed_settlement_m": self.bed_settlement_m,
            "bed_porosity": self.bed_porosity,
            "bed_mean_diameter_m": self.bed_mean_diameter_m,
            "bed_min_diameter_m": self.bed_min_diameter_m,
            "bed_max_diameter_m": self.bed_max_diameter_m,
            "bed_crushing_events": self.bed_crushing_events,
            "bed_max_stress_Pa": self.bed_max_stress_Pa,
            "bed_macroscopic_strength_Pa": self.bed_macroscopic_strength_Pa,
            "energy_audit": self.energy_audit,
            "unfunded_surface_energy_J": self.unfunded_surface_energy_J,
            "surface_energy_J": self.surface_energy_J,
            "released_elastic_energy_J": self.released_elastic_energy_J,
            "fragment_diameters_m": self.fragment_diameters_m,
            "gs_fit": self.gs_fit,
            "second_gen_events": self.second_gen_events,
            "second_gen_fraction": self.second_gen_fraction,
            "negative_control_passed": self.negative_control_passed,
        }


@dataclass
class ScanReport:
    """Aggregated results from the full c_R × d scan."""

    results: list[ShapeProxyResult]
    material: WeibullStrength
    gamma: float
    seed: int

    # Derived metrics
    porosity_vs_cR: dict[str, float]
    strength_vs_cR: dict[str, float]
    energy_gap_vs_cR: dict[str, float]
    gs_exponent_vs_cR: dict[str, float]

    # Criterion verdicts
    c1_pass: bool = False
    c2_pass: bool = False
    c3_pass: bool = False
    c4_pass: bool = False
    c5_pass: bool = False
    c6_pass: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "material": {
                "d0_m": self.material.d0,
                "sigma0_Pa": self.material.sigma0,
                "m": self.material.m,
            },
            "gamma_J_per_m2": self.gamma,
            "seed": self.seed,
            "n_cases": len(self.results),
            "results": [r.as_dict() for r in self.results],
            "porosity_vs_cR": self.porosity_vs_cR,
            "strength_vs_cR": self.strength_vs_cR,
            "energy_gap_vs_cR": self.energy_gap_vs_cR,
            "gs_exponent_vs_cR": self.gs_exponent_vs_cR,
            "c1_pass": self.c1_pass,
            "c2_pass": self.c2_pass,
            "c3_pass": self.c3_pass,
            "c4_pass": self.c4_pass,
            "c5_pass": self.c5_pass,
            "c6_pass": self.c6_pass,
        }


# --------------------------------------------------------------------------
# Helper functions
# --------------------------------------------------------------------------

def compute_bed_porosity(positions: np.ndarray, radii: np.ndarray,
                         bed_height: float, bed_area: float | None = None) -> float:
    """Compute the porosity of a 1D bed.

    For a 1D column of spheres, porosity = 1 - (total particle volume) / (bed volume).
    Bed volume = bed_area * bed_height.
    
    If bed_area is not specified, it is estimated from the particle radii as
    the area of a circle with radius = max(radii) * 2 (to contain all particles).
    
    Note: For overlapping particles (pre-loaded bed), the particle volume may exceed
    the bed volume, so we cap the solid fraction at 1.0 (porosity = 0).
    """
    n = len(radii)
    if n == 0 or bed_height <= 0:
        return 1.0
    particle_volume = sum((4.0 / 3.0) * math.pi * r ** 3 for r in radii)
    if bed_area is None:
        # Estimate bed area from particle radii
        max_radius = float(np.max(radii)) if len(radii) > 0 else 1e-3
        bed_area = math.pi * (2.0 * max_radius) ** 2  # Circle with diameter = 2 * max_radius
    bed_volume = bed_area * bed_height
    if bed_volume <= 0:
        return 1.0
    solid_fraction = particle_volume / bed_volume
    # Cap at 1.0 to avoid negative porosity (overlapping particles)
    return max(0.0, min(1.0, 1.0 - solid_fraction))


def compute_macroscopic_strength(max_force: float, bed_cross_section: float) -> float:
    """Compute macroscopic crushing strength from max force and cross-section."""
    if bed_cross_section <= 0:
        return 0.0
    return max_force / bed_cross_section


def compute_energy_gap(audit: dict[str, float]) -> float:
    """Compute the unfunded surface energy gap from the energy audit."""
    return audit.get("unfunded_surface_energy_J", 0.0)


# --------------------------------------------------------------------------
# Single replacement case
# --------------------------------------------------------------------------

def run_replacement_case(c_R: float, diameter_m: float, *,
                         n_events: int = N_REPLACEMENTS,
                         seed: int = SEED) -> ShapeProxyResult:
    """Run n_events crushing replacements with a given c_R and diameter.

    This tests the replacement operator in isolation, measuring mass/momentum
    conservation and fragment spectrum.
    """
    rng = np.random.default_rng(seed)
    fragmenter = Fragmenter(k=8, n=0.8, contact_radius_fraction=c_R)
    ledger = MassMomentumLedger(gamma=GAMMA)

    max_mass_residual = 0.0
    max_momentum_residual = 0.0
    all_diameters: list[float] = []

    for event in range(n_events):
        parent = Particle(
            position=rng.normal(size=3) * 1e-3,
            velocity=rng.normal(size=3) * 0.1,
            radius=0.5 * diameter_m,
            mass=sphere_mass(diameter_m, 917.0),
            strength=MATERIAL.median_strength(diameter_m),
            lineage=event, generation=0,
        )
        result = fragmenter.split(parent, density=917.0, rng=rng,
                                  separation_energy_J=1e-7)
        ledger.record_replacement(result, released_elastic_energy_J=1e-7)
        max_mass_residual = max(max_mass_residual, result.mass_residual())
        max_momentum_residual = max(max_momentum_residual, result.momentum_residual())
        all_diameters.extend(result.diameters.tolist())

    # Fit Gaudin-Schuhmann to the pooled fragments
    gs_fit = {}
    if len(all_diameters) >= 3:
        try:
            gs_fit = fit_gaudin_schuhmann(all_diameters)
        except (ZeroDivisionError, RuntimeError, ValueError):
            gs_fit = {}

    return ShapeProxyResult(
        c_R=c_R,
        diameter_m=diameter_m,
        diameter_mm=diameter_m * 1e3,
        seed=seed,
        n_replacements=n_events,
        max_mass_residual=max_mass_residual,
        max_momentum_residual=max_momentum_residual,
        bed_initial_height_m=0.0,  # Not applicable for replacement-only case
        bed_final_height_m=0.0,
        bed_settlement_m=0.0,
        bed_porosity=0.0,
        bed_mean_diameter_m=float(np.mean(all_diameters)) if all_diameters else 0.0,
        bed_min_diameter_m=float(np.min(all_diameters)) if all_diameters else 0.0,
        bed_max_diameter_m=float(np.max(all_diameters)) if all_diameters else 0.0,
        bed_crushing_events=n_events,
        bed_max_stress_Pa=0.0,
        bed_macroscopic_strength_Pa=0.0,
        energy_audit=ledger.audit(
            elastic_energy_J=0.0, kinetic_energy_J=0.0,
            initial_elastic_energy_J=0.0, initial_kinetic_energy_J=0.0),
        unfunded_surface_energy_J=ledger.unfunded_surface_energy_J,
        surface_energy_J=ledger.surface_energy_J,
        released_elastic_energy_J=ledger.released_elastic_energy_J,
        fragment_diameters_m=all_diameters,
        gs_fit=gs_fit,
        second_gen_events=0,
        second_gen_fraction=0.0,
    )


# --------------------------------------------------------------------------
# 1D bed compression case
# --------------------------------------------------------------------------

def run_bed_compression_case(c_R: float, diameter_m: float, *,
                             count: int = BED_COUNT,
                             platen_velocity: float = PLATEN_VELOCITY,
                             steps: int | None = None,
                             seed: int = SEED) -> ShapeProxyResult:
    """Run a 1D granular bed compression with a given c_R and diameter.

    This measures bed porosity, crushing work, macroscopic strength, and
    energy closure.
    """
    if steps is None:
        steps = _compute_bed_steps(diameter_m)
    """Run a 1D granular bed compression with a given c_R and diameter.

    This measures bed porosity, crushing work, macroscopic strength, and
    energy closure.
    """
    # Create the bed configuration
    config = CrushingConfig(
        density=917.0,
        contact_stiffness=1.0e6,
        friction_coefficient=0.4,
        gamma=GAMMA,
        weibull=MATERIAL,
        fragmenter=Fragmenter(k=8, n=0.8, contact_radius_fraction=c_R),
        max_generation=2,  # Allow second-generation crushing
        dt_safety=0.1,
        record_every=100,
        seed=seed,
    )

    # Create the 1D bed with initial overlap to ensure contact
    # The overlap is a fraction of the particle radius to pre-load the bed
    initial_overlap = 0.1 * diameter_m  # 10% overlap
    engine = CrushingDEM.column_bed(
        count=count,
        diameter=diameter_m,
        config=config,
        seed=seed,
        initial_overlap=initial_overlap,
    )

    # Set platen velocity
    engine.platen_velocity = platen_velocity

    # Record initial state
    initial_height = float(engine.top_platen_z - engine.bottom_platen_z)
    initial_radii = engine.radii.numpy().copy()

    # Run the compression
    diagnostics = engine.run(steps)

    # Record final state
    final_height = float(engine.top_platen_z - engine.bottom_platen_z)
    settlement = initial_height - final_height
    final_radii = engine.radii.numpy()
    final_positions = engine.positions.numpy()

    # Compute porosity
    porosity = compute_bed_porosity(final_positions, final_radii, final_height)

    # Compute macroscopic strength
    max_force = diagnostics.get("max_stress_Pa", 0.0) * math.pi * (diameter_m / 2) ** 2
    macroscopic_strength = compute_macroscopic_strength(max_force, math.pi * (diameter_m / 2) ** 2)

    # Get energy audit
    energy_audit = diagnostics.get("energy_audit", {})

    # Get fragment spectrum
    fragment_diameters = diagnostics.get("diameters_m", [])
    gs_fit = {}
    if len(fragment_diameters) >= 3:
        try:
            gs_fit = fit_gaudin_schuhmann(fragment_diameters)
        except (ZeroDivisionError, RuntimeError, ValueError):
            gs_fit = {}

    # Count second-generation events
    second_gen_events = sum(1 for p in engine.particles if p.generation >= 2)
    second_gen_fraction = second_gen_events / len(engine.particles) if engine.particles else 0.0

    return ShapeProxyResult(
        c_R=c_R,
        diameter_m=diameter_m,
        diameter_mm=diameter_m * 1e3,
        seed=seed,
        n_replacements=0,  # Not applicable for bed case
        max_mass_residual=0.0,
        max_momentum_residual=0.0,
        bed_initial_height_m=initial_height,
        bed_final_height_m=final_height,
        bed_settlement_m=settlement,
        bed_porosity=porosity,
        bed_mean_diameter_m=float(np.mean(fragment_diameters)) if fragment_diameters else diameter_m,
        bed_min_diameter_m=float(np.min(fragment_diameters)) if fragment_diameters else diameter_m,
        bed_max_diameter_m=float(np.max(fragment_diameters)) if fragment_diameters else diameter_m,
        bed_crushing_events=diagnostics.get("crushing_events", 0),
        bed_max_stress_Pa=diagnostics.get("max_stress_Pa", 0.0),
        bed_macroscopic_strength_Pa=macroscopic_strength,
        energy_audit=energy_audit,
        unfunded_surface_energy_J=energy_audit.get("unfunded_surface_energy_J", 0.0),
        surface_energy_J=energy_audit.get("surface_energy_J", 0.0),
        released_elastic_energy_J=energy_audit.get("released_elastic_energy_J", 0.0),
        fragment_diameters_m=fragment_diameters,
        gs_fit=gs_fit,
        second_gen_events=second_gen_events,
        second_gen_fraction=second_gen_fraction,
    )


# --------------------------------------------------------------------------
# Negative control case
# --------------------------------------------------------------------------

def run_negative_control(c_R: float, diameter_m: float, *,
                         count: int = BED_COUNT,
                         steps: int = 500,
                         seed: int = SEED) -> bool:
    """Run a negative control: crushing disabled, PSD should not change.

    Returns True if the negative control passes (no crushing events, PSD unchanged).
    """
    config = CrushingConfig(
        density=917.0,
        contact_stiffness=1.0e6,
        friction_coefficient=0.4,
        gamma=GAMMA,
        weibull=MATERIAL,
        fragmenter=Fragmenter(k=8, n=0.8, contact_radius_fraction=c_R),
        crushing_enabled=False,  # Disable crushing
        dt_safety=0.1,
        record_every=100,
        seed=seed,
    )

    engine = CrushingDEM.column_bed(
        count=count,
        diameter=diameter_m,
        config=config,
        seed=seed,
    )

    initial_diameters = engine.diameters.numpy().copy()
    engine.run(steps)

    # Check: no crushing events and PSD unchanged
    no_crushing = engine.crushing_events == 0
    pds_unchanged = np.array_equal(engine.diameters.numpy(), initial_diameters)

    return no_crushing and pds_unchanged


# --------------------------------------------------------------------------
# Full scan
# --------------------------------------------------------------------------

def run_full_scan(replacements_only: bool = False,
                  seed: int = SEED) -> ScanReport:
    """Run the full c_R × d scan.

    Parameters
    ----------
    replacements_only : bool
        If True, only run the replacement operator cases (fast).
        If False, run both replacement and bed compression cases.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    ScanReport
        Aggregated results from the full scan.
    """
    results: list[ShapeProxyResult] = []

    # Run replacement cases for all (c_R, d) combinations
    for c_R in CR_VALUES:
        for diameter_m in DIAMETERS_M:
            result = run_replacement_case(c_R, diameter_m, seed=seed)
            results.append(result)

    # Run bed compression cases for all (c_R, d) combinations
    if not replacements_only:
        for c_R in CR_VALUES:
            for diameter_m in DIAMETERS_M:
                result = run_bed_compression_case(c_R, diameter_m, seed=seed)
                results.append(result)

    # Run negative controls for a subset
    negative_controls_passed = {}
    for c_R in CR_VALUES:
        nc_passed = run_negative_control(c_R, DIAMETERS_M[0], seed=seed)
        negative_controls_passed[c_R] = nc_passed
        # Update the corresponding result
        for r in results:
            if r.c_R == c_R and r.diameter_mm == DIAMETERS_MM[0]:
                r.negative_control_passed = nc_passed

    # Compute derived metrics
    porosity_vs_cR = {}
    strength_vs_cR = {}
    energy_gap_vs_cR = {}
    gs_exponent_vs_cR = {}

    for c_R in CR_VALUES:
        bed_results = [r for r in results if r.c_R == c_R and r.bed_porosity > 0]
        if bed_results:
            porosity_vs_cR[c_R] = np.mean([r.bed_porosity for r in bed_results])
            strength_vs_cR[c_R] = np.mean([r.bed_macroscopic_strength_Pa for r in bed_results])
            energy_gap_vs_cR[c_R] = np.mean([r.unfunded_surface_energy_J for r in bed_results])
            gs_exponents = [r.gs_fit.get("n", 0) for r in bed_results if r.gs_fit]
            if gs_exponents:
                gs_exponent_vs_cR[c_R] = np.mean(gs_exponents)

    # Criterion verdicts
    c1_pass = all(r.max_mass_residual <= 1e-12 and r.max_momentum_residual <= 1e-12
                  for r in results if r.n_replacements > 0)
    c2_pass = all(r.gs_fit.get("r_squared", 0) >= 0.98 for r in results if r.gs_fit)
    c3_pass = all(r.bed_macroscopic_strength_Pa > 0 for r in results if r.bed_porosity > 0)
    c4_pass = all(r.negative_control_passed for r in results if r.negative_control_passed is not None)
    c5_pass = all(r.energy_audit.get("residual_relative", 1.0) <= 0.02
                  for r in results if r.energy_audit)
    c6_pass = all(negative_controls_passed.values())

    return ScanReport(
        results=results,
        material=MATERIAL,
        gamma=GAMMA,
        seed=seed,
        porosity_vs_cR=porosity_vs_cR,
        strength_vs_cR=strength_vs_cR,
        energy_gap_vs_cR=energy_gap_vs_cR,
        gs_exponent_vs_cR=gs_exponent_vs_cR,
        c1_pass=c1_pass,
        c2_pass=c2_pass,
        c3_pass=c3_pass,
        c4_pass=c4_pass,
        c5_pass=c5_pass,
        c6_pass=c6_pass,
    )


# --------------------------------------------------------------------------
# Report generation
# --------------------------------------------------------------------------

def save_report(report: ScanReport, output_dir: str | Path = "artifacts/shape_proxy_scan") -> Path:
    """Save the scan report to JSON."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "scan_report.json"
    with open(output_path, "w") as f:
        json.dump(report.as_dict(), f, indent=2)
    return output_path


def print_summary(report: ScanReport) -> None:
    """Print a human-readable summary of the scan results."""
    print("=" * 80)
    print("Shape Proxy Scan Report (m34388)")
    print("=" * 80)
    print(f"\nMaterial: Weibull(d0={report.material.d0*1e3:.1f}mm, sigma0={report.material.sigma0/1e6:.1f}MPa, m={report.material.m})")
    print(f"Surface energy: {report.gamma} J/m^2")
    print(f"Seed: {report.seed}")
    print(f"Cases: {len(report.results)}")

    print("\n--- Criterion Verdicts ---")
    print(f"C1 (Mass/momentum conservation): {'PASS' if report.c1_pass else 'FAIL'}")
    print(f"C2 (Gaudin-Schuhmann fit R^2 >= 0.98): {'PASS' if report.c2_pass else 'FAIL'}")
    print(f"C3 (Macroscopic strength > 0): {'PASS' if report.c3_pass else 'FAIL'}")
    print(f"C4 (Negative control): {'PASS' if report.c4_pass else 'FAIL'}")
    print(f"C5 (Energy closure residual <= 2%): {'PASS' if report.c5_pass else 'FAIL'}")
    print(f"C6 (All negative controls pass): {'PASS' if report.c6_pass else 'FAIL'}")

    print("\n--- Porosity vs c_R ---")
    for c_R, porosity in report.porosity_vs_cR.items():
        print(f"  c_R={c_R:.1f}: porosity={porosity:.4f}")

    print("\n--- Macroscopic Strength vs c_R ---")
    for c_R, strength in report.strength_vs_cR.items():
        print(f"  c_R={c_R:.1f}: sigma_c={strength/1e6:.2f} MPa")

    print("\n--- Energy Gap vs c_R ---")
    for c_R, gap in report.energy_gap_vs_cR.items():
        print(f"  c_R={c_R:.1f}: unfunded_surface_energy={gap:.6f} J")

    print("\n--- Gaudin-Schuhmann Exponent vs c_R ---")
    for c_R, n in report.gs_exponent_vs_cR.items():
        print(f"  c_R={c_R:.1f}: n={n:.3f}")

    print("\n--- Detailed Results ---")
    for r in report.results:
        if r.bed_porosity > 0:
            print(f"  c_R={r.c_R:.1f}, d={r.diameter_mm:.1f}mm: "
                  f"porosity={r.bed_porosity:.4f}, "
                  f"sigma_c={r.bed_macroscopic_strength_Pa/1e6:.2f}MPa, "
                  f"events={r.bed_crushing_events}, "
                  f"unfunded={r.unfunded_surface_energy_J:.6f}J")


# --------------------------------------------------------------------------
# CLI entry point
# --------------------------------------------------------------------------

def main():
    """Run the full scan and save the report."""
    import argparse
    parser = argparse.ArgumentParser(description="Shape proxy scan for m34388")
    parser.add_argument("--replacements-only", action="store_true",
                        help="Only run replacement operator cases (fast)")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed")
    parser.add_argument("--output", type=str, default="artifacts/shape_proxy_scan",
                        help="Output directory")
    args = parser.parse_args()

    print(f"Running shape proxy scan (seed={args.seed})...")
    report = run_full_scan(replacements_only=args.replacements_only, seed=args.seed)

    print("\nSaving report...")
    output_path = save_report(report, args.output)
    print(f"Report saved to: {output_path}")

    print_summary(report)

    return report


if __name__ == "__main__":
    main()
