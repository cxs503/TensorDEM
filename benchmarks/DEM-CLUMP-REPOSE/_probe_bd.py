#!/usr/bin/env python3
"""Block-drop mu_roll probe (m35698): clump vs sphere repose angle vs
mu_roll at n=500, to pick the mu_roll for the n=5000 full run."""
from __future__ import annotations
import sys, time, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib.util
spec = importlib.util.spec_from_file_location(
    "demclumppose", str(Path(__file__).resolve().parent / "run.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

N = int(sys.argv[1]) if len(sys.argv) > 1 else 500
out = []
for shape in ["dumbbell", "sphere"]:
    for mu_roll in [0.4, 0.6, 0.8]:
        t0 = time.time()
        r = mod.run_drop(shape, N, 0, 0.5, mu_roll)
        wall = time.time() - t0
        r.pop("positions", None)
        r["mu_roll"] = mu_roll
        r["n_target"] = N
        r["wall_s"] = round(wall, 1)
        out.append(r)
        print(json.dumps({k: r[k] for k in
                          ["shape", "mu_roll", "n_particles",
                           "angle_profile_deg", "angle_hull_deg",
                           "quiesced", "wall_s"]}), flush=True)
Path("_probe_bd_out.json").write_text(json.dumps(out, indent=1))
print("DONE")
