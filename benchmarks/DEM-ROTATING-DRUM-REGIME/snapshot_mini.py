#!/usr/bin/env python3
"""m35188: coarse-resolution (d=5 mm) bed snapshots for the report figure.

Production points run at d=1 mm on the cluster; these local runs use a 10x
coarser bed (same R, same Fr, same dt) purely to illustrate the regime
structure (ceasing / rolling / cataracting) in the report. Each run is a
short test (<10 min, 1 core).
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "benchmarks", "DEM-ROTATING-DRUM-REGIME"))

import numpy as np  # noqa: E402
import run_point  # noqa: E402


def main() -> None:
    fr = float(sys.argv[1])
    revs = float(sys.argv[2])
    out = sys.argv[3]

    case = json.load(open(os.path.join(HERE, "case.json")))
    mini = json.loads(json.dumps(case))
    mini["params"]["diameter_m"] = 0.005
    mini["execution"]["settle_time_s"] = 0.01
    mini["execution"]["sample_every"] = 50

    cfg = run_point.build_config(mini)
    from tensordem.drum_flow.regimes import omega_for_froude, make_drum_state
    from tensordem.drum_flow.kernel import run_drum

    omega = omega_for_froude(fr, cfg.radius, cfg.gravity)
    st = make_drum_state(cfg, mini["params"]["fill_fraction"], omega, seed=mini["execution"]["seed"])
    outd = run_drum(st, revolutions=revs, measure_last=min(1.0, revs), settle_time=0.01,
                    sample_every=50, keep_snapshot=True)
    snap = outd["snapshot"]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.savez(out, pos=snap["pos"], nn=snap["nn_contacts"],
             fr=np.array([fr]), omega=np.array([omega]), n=np.array([st.pos.shape[0]]))
    print(json.dumps({"fr": fr, "revs": revs, "n": int(st.pos.shape[0]),
                      "steps": int(outd["steps"]), "out": out}))


if __name__ == "__main__":
    main()
