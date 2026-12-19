"""Regression tests for the R3 vibrating-bed benchmark implementation.

The R2 benchmark applied an oscillatory wall *velocity* to a stationary wall.
That changes contact damping but never translates the boundary, so it cannot
represent a vertically shaken bed.  These tests pin the benchmark to the
repository's validated kinematic-base path and to the case-spec restitution.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

from tensordem.granular_identifiability import restitution_to_zeta, zeta_to_restitution
from tensordem.segregation.bed2d import BidisperseBed

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks" / "DEM-VIBRATING-BED-CONVECTION" / "run.py"
SPEC = importlib.util.spec_from_file_location("dem_vibrating_bed_run_r3", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
BENCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BENCH)


def test_case_restitution_is_mapped_to_contact_damping() -> None:
    assert BENCH.RESTITUTION == 0.5
    assert BENCH.ZETA == restitution_to_zeta(BENCH.RESTITUTION)
    assert math.isclose(
        zeta_to_restitution(BENCH.ZETA), BENCH.RESTITUTION, rel_tol=0.0, abs_tol=1e-14
    )


def test_initial_bed_is_packed_instead_of_a_sparse_gas() -> None:
    pos, radii = BENCH._generate_particles(
        1500, BENCH.BOX_M, BENCH.RADIUS_M, BENCH.SEED
    )
    assert pos.shape == (1500, 2)
    assert float(pos[:, 1].max()) < 0.05
    # The 0.1 % lattice opening must keep every initial pair non-overlapping.
    from scipy.spatial import cKDTree

    pairs = cKDTree(pos).query_pairs(2.0 * BENCH.RADIUS_M, output_type="ndarray")
    assert len(pairs) == 0


def test_benchmark_builder_uses_validated_kinematic_base() -> None:
    system = BENCH._build_system(8, 0.05, 0.002)
    assert isinstance(system, BidisperseBed)
    assert system.base_index == 0
    assert system.walls[1, 0, 1] <= -BENCH.A_M
    assert math.isclose(system.config.zeta, BENCH.ZETA, rel_tol=0.0, abs_tol=1e-15)

    system.time = 0.0
    system.set_vibration(amplitude=BENCH.A_M, frequency=BENCH.OMEGA_RAD_PER_S)
    assert math.isclose(system.base_position(), 0.0, abs_tol=1e-15)
    assert math.isclose(system.base_speed(), BENCH.V_WALL_AMP, rel_tol=1e-14)

    system.time = math.pi / (2.0 * BENCH.OMEGA_RAD_PER_S)
    assert math.isclose(system.base_position(), BENCH.A_M, rel_tol=1e-14)
    assert math.isclose(system.base_speed(), 0.0, abs_tol=1e-14)


def test_driven_base_translates_the_boundary_each_step() -> None:
    """The benchmark path must move the wall, not only its contact velocity."""
    system = BENCH._build_system(1, 0.05, 0.002)
    system.time = 0.0
    system.set_vibration(amplitude=BENCH.A_M, frequency=BENCH.OMEGA_RAD_PER_S)
    system.step(100)
    expected = BENCH.A_M * math.sin(BENCH.OMEGA_RAD_PER_S * (system.time - BENCH.DT_S))
    assert math.isclose(
        system.walls[system.base_index, 0, 1], expected, rel_tol=1e-12, abs_tol=1e-15
    )
    assert abs(system.walls[system.base_index, 0, 1]) > 1e-5
