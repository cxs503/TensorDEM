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
