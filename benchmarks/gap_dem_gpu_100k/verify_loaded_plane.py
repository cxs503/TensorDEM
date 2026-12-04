"""Verify force and opening impulse on a precracked, compressed lattice interface."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from benchmark_gpu_throughput import IceDEM3D, _make_config, final_pair_counts, get_device_info


def run(size=47, device="cpu", *, cache_contact_candidates=False):
    if size < 3:
        raise ValueError("at least three columns are required")
    cfg = _make_config(size, size, size, device)
    sim = IceDEM3D(cfg, cache_contact_candidates=cache_contact_candidates)
    # Split on an inter-column plane and keep all original particle and bond IDs.
    column = torch.arange(len(sim.positions), device=sim.device) % size
    left = column < size // 2
    i, j = sim.pairs.T
    crossing = left[i] != left[j]
    sim.alive[crossing] = False
    overlap = .002
    sim.positions[left, 0] += overlap/2
    sim.positions[~left, 0] -= overlap/2

    expected_broken = (3*size - 2)**2
    expected_contacts = size**2
    pair_force = cfg.contact_stiffness * overlap
    expected_force = expected_contacts * pair_force
    expected_energy = expected_contacts * .5 * cfg.contact_stiffness * overlap**2
    pre = final_pair_counts(sim)
    assert sim.broken_bonds == expected_broken
    assert pre["unbonded_overlaps"] == expected_contacts
    force, _ = sim.forces(update_fracture=False, update_history=False)
    reference = torch.zeros_like(force)
    reference[column == size//2 - 1, 0] = -pair_force
    reference[column == size//2, 0] = pair_force
    torch.testing.assert_close(force, reference, rtol=0, atol=1e-10)
    energy = sim.diagnostics()["particle_contact_energy_J"]
    np.testing.assert_allclose(energy, expected_energy, rtol=1e-11)

    def advance():
        if sim.device.type == "cuda":
            torch.cuda.synchronize(sim.device)
        start = time.perf_counter()
        sim.step()
        if sim.device.type == "cuda":
            torch.cuda.synchronize(sim.device)
        return time.perf_counter() - start

    warmup = advance()
    expected_velocity = reference * sim.dt / cfg.mass
    torch.testing.assert_close(sim.velocities, expected_velocity, rtol=1e-12, atol=1e-13)
    velocity_error = float((sim.velocities - expected_velocity).abs().max())
    first_impulse = float(sim.velocities[~left, 0].sum()) * cfg.mass
    np.testing.assert_allclose(first_impulse, expected_force * sim.dt, rtol=1e-11)
    measured = advance()
    post = final_pair_counts(sim)
    assert post["unbonded_overlaps"] == expected_contacts and sim.broken_bonds == expected_broken
    def digest(field):
        return hashlib.sha256(field.detach().cpu().numpy().astype("<f8", copy=False).tobytes()).hexdigest()
    evidence = dict(size=size, device=device, particles=size**3, overlap_m=overlap,
                    dt_s=sim.dt, steps=2, prescribed_broken_bonds=expected_broken,
                    reference_contacts=expected_contacts, before=pre, after=post,
                    reference_force_N=expected_force, right_half_force_N=float(force[~left, 0].sum()),
                    max_nodal_force_error_N=float((force-reference).abs().max()),
                    reference_contact_energy_J=expected_energy, contact_energy_J=energy,
                    right_half_impulse_N_s=first_impulse, reference_first_impulse_N_s=expected_force*sim.dt,
                    max_first_velocity_error_m_s=velocity_error,
                    final_positions_sha256=digest(sim.positions), final_velocities_sha256=digest(sim.velocities))
    timings = dict(hardware=get_device_info(device), warmup_step_s=warmup, measured_second_step_s=measured,
                   particles_steps_per_s=size**3/measured)
    return evidence, timings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=47)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cache-contact-candidates", action="store_true")
    parser.add_argument("--timing-output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    evidence, timings = run(args.size, args.device, cache_contact_candidates=args.cache_contact_candidates)
    if args.timing_output:
        args.timing_output.write_text(json.dumps(timings, indent=2)+"\n")
    print(json.dumps(evidence, indent=2, allow_nan=False))
