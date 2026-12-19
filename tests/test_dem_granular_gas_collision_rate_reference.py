"""Regression test (R3/m33402): the benchmark reference must be the correct
2-D Enskog collision frequency, not the R1/R2 non-Enskog value.

The R1/R2 benchmark compared the measured collision frequency against
``nu = n d v_rel_mean = 2 n d sqrt(kT/m) = 2.0 s^-1``, which is 1.77x too
small: it uses ``S = d`` instead of the correct 2-D hard-core capture width
``S = 2 d``, and ``v_rel_mean = 2 sqrt(kT/m)`` instead of the correct
2-D Maxwellian mean *relative* speed ``E|g| = sqrt(pi kT/m)``.  Against the
correct Enskog reference ``nu = n * 2 d * sqrt(pi kT/m) = 3.5449 s^-1`` the
same measured (dimensionless) ``nu_sim = 0.00315`` is ~11% low, i.e. inside
the 20% tolerance.

This test pins the benchmark's ``run.py`` reference to the correct Enskog
value (it fails if the R1/R2 ``2.0 s^-1`` reference is ever reintroduced) and
checks a short simulation lands within the 20% tolerance.
"""
import importlib.util
import math
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tensordem import granular_gas as gg  # noqa: E402

# Load the benchmark's run.py by path (module-level constants only; the
# ``if __name__ == "__main__"`` guard keeps the simulation from running).
_BENCH_RUN = ROOT / "benchmarks" / "DEM-GRANULAR-GAS-COLLISION-RATE" / "run.py"
_spec = importlib.util.spec_from_file_location("bench_granular_gas_collision_rate", _BENCH_RUN)
bench_run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench_run)


def test_benchmark_si_reference_is_enskog():
    """NU_REF_SI must be n*2d*sqrt(pi*kT/m) = 3.5449 s^-1 (not 2.0)."""
    n_si = 1000.0          # m^-2
    d_si = 0.001           # m
    theta_si = 1.0         # m^2/s^2 (kT/m)
    nu_correct = n_si * (2.0 * d_si) * math.sqrt(math.pi * theta_si)
    assert abs(bench_run.NU_REF_SI - nu_correct) < 1e-12, (
        f"benchmark NU_REF_SI={bench_run.NU_REF_SI} != Enskog {nu_correct}"
    )
    # The R1/R2 wrong value (2.0 s^-1) must not be used
    assert abs(bench_run.NU_REF_SI - 2.0) > 1.0


def test_benchmark_dimless_reference_matches_module_theory():
    """NU_REF_DIMLESS must equal the module's theory_collision_frequency."""
    n_dimless = 1000.0 / (1.0 / 0.001) ** 2   # = 1e-3 (sigma = 1 units)
    nu_theory = gg.theory_collision_frequency(2, n_dimless, 1.0)
    assert abs(bench_run.NU_REF_DIMLESS - nu_theory) < 1e-15, (
        f"benchmark NU_REF_DIMLESS={bench_run.NU_REF_DIMLESS} "
        f"!= module theory {nu_theory}"
    )
    # consistency: NU_REF_DIMLESS = NU_REF_SI * T_0
    assert abs(bench_run.NU_REF_DIMLESS - bench_run.NU_REF_SI * bench_run.T_0) < 1e-15


def test_short_simulation_within_tolerance():
    """A short elastic-gas run lands within 20% of the Enskog value."""
    cfg = gg.GasConfig(
        dim=2,
        n_particles=1000,
        packing=1000 * math.pi * 0.25 / (1.0 / 0.001) ** 2,
        restitution=1.0,
        kn=10000.0,
        dt_per_contact=20.0,
        theta0=1.0,
        steps=50_000,
        sample_every=100,
        stop_ratio=1e9,
        seed=1,
        record_velocity=False,
    )
    run = gg.simulate_cooling(cfg)
    nu_sim = 2.0 * run.impacts[-1] / (1000.0 * run.times[-1])
    nu_ref = gg.theory_collision_frequency(2, cfg.number_density, 1.0)
    rel = abs(nu_sim - nu_ref) / nu_ref
    assert rel <= 0.2, (
        f"nu_sim={nu_sim:.6f} nu_ref={nu_ref:.6f} rel={rel:.3f} "
        f"(tolerance 0.2)"
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
