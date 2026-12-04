"""Reproduce the deterministic bonded workload census on CPU, independent of timing."""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from itertools import combinations
from math import prod
from pathlib import Path

import numpy as np
import torch

from benchmark_gpu_throughput import IceDEM3D, _make_config, final_pair_counts


def small_reference(geometry: str) -> dict:
    cfg = replace(_make_config(5, 4, 5, "cpu"), radius=0.25, geometry=geometry)
    sim = IceDEM3D(cfg)
    xyz = sim.positions.numpy()
    # Exhaustively enumerate particles using their physical coordinates.
    reference = [(i, j) for i, j in combinations(range(len(xyz)), 2)
                 if np.max(np.abs(xyz[i] - xyz[j])) <= 2 * cfg.radius]
    pairs = np.asarray(reference)
    distances = np.linalg.norm(xyz[pairs[:, 0]] - xyz[pairs[:, 1]], axis=1)
    np.testing.assert_array_equal(sim.pairs.numpy(), pairs)
    np.testing.assert_allclose(sim.rest_lengths.numpy(), distances, atol=1e-15, rtol=0)
    return {"particles": len(xyz), "reference_pairs": len(reference),
            "max_rest_length_error_m": float(np.max(np.abs(sim.rest_lengths.numpy() - distances)))}


def broken_contact_reference() -> list[int]:
    cfg = replace(_make_config(3, 3, 3, "cpu"), radius=0.25)
    sim = IceDEM3D(cfg)
    counts = [final_pair_counts(sim)["unbonded_overlaps"]]
    sim.positions[0, 0] += 0.01
    xyz = sim.positions.numpy()
    overlaps = [(i, j) for i, j in combinations(range(len(xyz)), 2)
                if np.linalg.norm(xyz[i] - xyz[j]) < 2 * cfg.radius]
    assert overlaps == [(0, 1)]
    counts.append(final_pair_counts(sim)["unbonded_overlaps"])
    sim.alive[(sim.pairs == torch.tensor([0, 1])).all(dim=1)] = False
    counts.append(final_pair_counts(sim)["unbonded_overlaps"])
    assert counts == [0, 0, 1]
    return counts


def verify(size: int) -> dict:
    cfg = _make_config(size, size, size, "cpu")
    sim = IceDEM3D(cfg)
    dims = (cfg.nx, cfg.ny, cfg.nz)
    # For each axis count ordered equal/adjacent indices. Remove self
    # pairs in 3-D and divide by two to get unordered neighbour pairs.
    expected = (prod(3 * d - 2 for d in dims) - prod(dims)) // 2
    assert len(sim.pairs) == expected
    for _ in range(2):
        sim.step()
    census = final_pair_counts(sim)
    assert census["live_bonds"] == expected and census["unbonded_overlaps"] == 0
    diameter = 2 * cfg.radius
    axis = np.arange(size, dtype=np.float64)
    short_gaps = sum(np.count_nonzero(np.diff((axis - origin) * diameter) < diameter)
                     for origin in ((size - 1) / 2, (size - 1) / 2, 0))
    assert census["overlapping_pairs"] == short_gaps * size**2

    def digest(tensor, dtype):
        return hashlib.sha256(tensor.numpy().astype(dtype, copy=False).tobytes()).hexdigest()

    return {"grid": list(dims), "particles": prod(dims), "radius_m": cfg.radius,
            "bond_stiffness_N_per_m": cfg.bond_stiffness, "dt_s": sim.dt, "steps": 2,
            "reference_bonds": expected, "bond_count_error": len(sim.pairs) - expected,
            "pair_ids_sha256_le_i64": digest(sim.pairs, "<i8"),
            "final_positions_sha256_le_f64": digest(sim.positions, "<f8"),
            "final_velocities_sha256_le_f64": digest(sim.velocities, "<f8"),
            "max_speed_m_per_s": float(torch.linalg.vector_norm(sim.velocities, dim=1).max()),
            "final_pair_counts": census, "box": small_reference("box"),
            "cylinder_xz": small_reference("cylinder_xz"),
            "unbonded_overlaps_before_compression_after_compression_after_break": broken_contact_reference()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=47)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.write_text(json.dumps(verify(args.size), indent=2) + "\n")
