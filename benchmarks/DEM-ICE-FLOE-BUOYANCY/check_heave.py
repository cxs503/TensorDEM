"""Compare the registered transient with the partially submerged prism heave solution."""
import json
import math
import sys
from pathlib import Path

def check(history):
    thickness, density_ratio, gravity, damping = 0.12, 0.9, 9.81, 0.7
    omega = math.sqrt(gravity / (density_ratio * thickness))
    wd = omega * math.sqrt(1 - damping**2)
    amplitude = (density_ratio - 0.5) * thickness
    if len(history) != 50:
        raise ValueError("Expected 50 samples in the registered 0.1 s trajectory")
    rows = []
    for index, sample in enumerate(history, 1):
        t = sample["t"]
        if not math.isclose(t, index * 0.002, abs_tol=1e-12):
            raise ValueError("Unexpected sample time")
        decay = math.exp(-damping * omega * t)
        z = amplitude * (decay * (math.cos(wd*t) + damping*omega/wd*math.sin(wd*t)) - 1)
        v = -amplitude * decay * omega**2 / wd * math.sin(wd*t)
        rows.append(dict(t=t, z_m=sample["z"], reference_z_m=z, vz_m_s=sample["vz"],
                         reference_vz_m_s=v, position_error=abs(sample["z"]-z)/amplitude,
                         velocity_error=abs(sample["vz"]-v)/(amplitude*omega)))
    passed = all(r["position_error"] <= 0.01 and r["velocity_error"] <= 0.01 for r in rows)
    return dict(tolerance=0.01, rows=rows, passed=passed)

if __name__ == "__main__":
    source, output = map(Path, sys.argv[1:])
    history = json.loads(source.read_text())["full_case_trees"]["spec_budget"]["history"]
    result = check(history)
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    raise SystemExit(0 if result["passed"] else 1)
