"""Grade a fresh production run against the pinned dissipative finite-chain reference."""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

def check(run):
    parameters = {"part2_n_particles": 64, "radius": .001, "density": 2500.,
                  "young_modulus": 2e11, "poisson_ratio": .30, "impact_velocity": 1.}
    if any(run["params"][k] != v for k, v in parameters.items()):
        raise ValueError("The reference requires the documented 64-bead chain.")
    refs = json.loads((HERE / "dissipative-comparison.json").read_text())
    refined, = json.loads((HERE / "dissipative-refined.json").read_text())
    by_e = {r["fine"]["e"]: r for r in refs}
    by_e[refined["fine"]["e"]] = refined
    rows = run["part2_restitution"]["sweep"]
    if set(rows) != {f"e_{e}" for e in (.5,.7,.9)}:
        raise ValueError("Missing or unexpected restitution cases.")
    results = []
    for e in (.5,.7,.9):
        observed = rows[f"e_{e}"]
        ref = by_e[e]
        if not ref["reference_stable"] or observed["restitution"] != e:
            raise ValueError("Unstable reference or mismatched restitution.")
        target, = [p for p in ref["fine"]["peaks"] if p["contact"] == 62]
        if observed["terminal_contact_index"] != 62:
            raise ValueError("Unexpected contact index.")
        force_error = abs(observed["first_peak_force_N"]/target["force_N"] - 1)
        time_error = abs(observed["t_arrival_s"]/target["time_s"] - 1)
        results.append(dict(e=e, force_error=force_error, time_error=time_error,
                            passed=force_error <= .10 and time_error <= .05))
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    results = check(json.loads(args.run.read_text()))
    print(json.dumps(results, indent=2, allow_nan=False))
    raise SystemExit(0 if all(row["passed"] for row in results) else 1)
