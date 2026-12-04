"""Compare contact-cell membership caching on the loaded 100k lattice in alternating order."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from verify_loaded_plane import run


def compare(expected, pairs):
    trials = []
    for pair in range(pairs):
        for enabled in ((False, True) if pair % 2 == 0 else (True, False)):
            start_wall, start_cpu = time.perf_counter(), time.process_time()
            evidence, timings = run(expected["size"], "cpu", cache_contact_candidates=enabled)
            cpu = time.process_time() - start_cpu
            wall = time.perf_counter() - start_wall
            if evidence != expected:
                raise ValueError("cache comparison changed the reference workload or final fields")
            trials.append(dict(pair=pair+1, cache_enabled=enabled, full_workload_wall_s=wall,
                               full_workload_cpu_s=cpu, measured_second_step_s=timings["measured_second_step_s"]))
    medians = {}
    for enabled in (False, True):
        timings = [t for t in trials if t["cache_enabled"] == enabled]
        medians["cached" if enabled else "uncached"] = {
            k: float(np.median([t[k] for t in timings]))
            for k in ("full_workload_wall_s", "full_workload_cpu_s", "measured_second_step_s")
        }
    return dict(particles=expected["particles"], cpu_intraop_threads=torch.get_num_threads(),
                torch_version=str(torch.__version__), final_positions_sha256=expected["final_positions_sha256"],
                final_velocities_sha256=expected["final_velocities_sha256"], trials=trials, medians=medians)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--pairs", type=int, default=4)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("at least one pair is required")
    torch.set_num_threads(1)
    print(json.dumps(compare(json.loads(args.reference.read_bytes()), args.pairs), indent=2))
