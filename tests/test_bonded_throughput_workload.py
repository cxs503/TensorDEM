"""Cross-check permanent topology and geometric contact census."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks/gap_dem_gpu_100k"))
from verify_bond_workload import broken_contact_reference, small_reference


@pytest.mark.parametrize("geometry", ["box", "cylinder_xz"])
def test_compact_bond_topology_matches_all_pairs(geometry):
    assert small_reference(geometry)["reference_pairs"] > 0


def test_compression_and_bond_failure_change_contact_census():
    assert broken_contact_reference() == [0, 0, 1]


@pytest.mark.parametrize("size", [4, 5])
def test_precracked_interface_force_and_impulse(size):
    from verify_loaded_plane import run

    result, _ = run(size)
    assert result["before"]["unbonded_overlaps"] == result["after"]["unbonded_overlaps"] == size**2
    assert result["right_half_force_N"] == pytest.approx(10 * size**2)
    assert result["contact_energy_J"] == pytest.approx(.01 * size**2)
