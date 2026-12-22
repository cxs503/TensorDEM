#!/usr/bin/env python
"""Three-axis GCI study of the DEM direct-navigation broken-ice resistance.

Case: V = 3 m/s, h_ice = 0.3 m, C_ice = 0.6 (campaign node p9033w3-n07).

Axes (three levels each, constant refinement ratio):

* particle diameter: mean floe diameter 15 / 10 / 6.667 m   (r = 1.5)
* time step:         8e-3 / 4e-3 / 2e-3 s                  (r = 2.0)
* domain width:      62.5 / 100 / 160 m                    (r = 1.6)

The base case (diameter 10 m, dt 4e-3 s, width 100 m) is the middle level of
every axis -- it is the "current result" the study adjudicates.

    python benchmarks/broken_ice_gci_study.py --jobs 16

Writes ``artifacts/broken_ice_gci_study/`` (cases.json, gci.json,
verdict.json, figures) and prints a summary JSON.  Every reported number is
injected from the campaign objects; nothing is typed by hand.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tensordem.broken_ice_resistance.gci import (AxisLevel, axis_gci,  # noqa: E402
                                                 study_verdict)
from tensordem.broken_ice_resistance.ledger import CaseSpec, ledger_sha256  # noqa: E402
from tensordem.broken_ice_resistance.simulate import run_case  # noqa: E402

ARTIFACT_DIR = ROOT / "artifacts" / "broken_ice_gci_study"

#: Campaign node base case: V = 3 m/s, h_ice = 0.3 m.
BASE = CaseSpec(name="gci_base", thickness_m=0.3, speed_m_s=3.0)

#: Axis definitions: name -> (ratio, {level_label: spec_changes}), ordered
#: fine -> coarse.  The middle level of every axis equals the base case.
AXES: dict[str, tuple[float, dict[str, dict]]] = {
    "particle_diameter": (1.5, {
        "fine":   {"mean_floe_radius_m": 10.0 / 3.0},   # diameter 6.667 m
        "medium": {"mean_floe_radius_m": 5.0},           # diameter 10 m
        "coarse": {"mean_floe_radius_m": 7.5},           # diameter 15 m
    }),
    "time_step": (2.0, {
        "fine":   {"time_step_s": 2.0e-3},
        "medium": {"time_step_s": 4.0e-3},
        "coarse": {"time_step_s": 8.0e-3},
    }),
    "domain_width": (1.6, {
        "fine":   {"domain_width_m": 62.5},
        "medium": {"domain_width_m": 100.0},
        "coarse": {"domain_width_m": 160.0},
    }),
}

#: Resolution parameter value per level (for the convergence plots).
AXIS_VALUES: dict[str, dict[str, float]] = {
    "particle_diameter": {"fine": 10.0 / 3.0 * 2.0, "medium": 10.0, "coarse": 15.0},
    "time_step": {"fine": 2.0e-3, "medium": 4.0e-3, "coarse": 8.0e-3},
    "domain_width": {"fine": 62.5, "medium": 100.0, "coarse": 160.0},
}


def build_specs() -> dict[str, CaseSpec]:
    """All nine study cases (axis, level) -> CaseSpec."""
    specs: dict[str, CaseSpec] = {}
    for axis, (_, levels) in AXES.items():
        for level, changes in levels.items():
            name = f"{axis}_{level}"
            specs[name] = BASE.with_(name=name, **changes)
    return specs


def _run_one(name: str, spec: CaseSpec) -> tuple[str, dict]:
    result = run_case(spec)
    payload = result.as_dict(include_series=(name == "time_step_medium"))
    return name, payload


def _run_item(item: tuple[str, CaseSpec]) -> tuple[str, dict]:
    """Picklable wrapper for ProcessPoolExecutor.map over (name, spec) pairs."""
    return _run_one(*item)


def run_study(jobs: int, progress=None) -> dict[str, dict]:
    specs = build_specs()
    results: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for name, payload in pool.map(_run_item, list(specs.items())):
            results[name] = payload
            if progress:
                progress(f"{name}: {payload['mean_kN']:.2f} kN "
                          f"({payload['wall_time_s']:.0f} s wall)")
    return results


def make_figures(results: dict[str, dict], axes: dict, out: Path) -> dict[str, Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths: dict[str, Path] = {}

    # -- convergence curves, one panel per axis -----------------------------
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.2))
    units = {"particle_diameter": "mean floe diameter [m]",
             "time_step": "time step [s]",
             "domain_width": "domain width [m]"}
    for ax, (name, record) in zip(axs, axes.items()):
        lv = record["levels"]  # fine -> coarse
        xs = [l["value"] for l in lv]
        ys = [l["resistance_kN"] for l in lv]
        errs = [2.0 * l["sem_kN"] for l in lv]
        ax.errorbar(xs, ys, yerr=errs, marker="o", ls="--", capsize=4)
        ax.set_xscale("log")
        ax.set_xlabel(units[name])
        ax.set_ylabel("R_ice [kN]")
        gci = record["gci_fine"]
        p = record["order"]
        if gci is not None and p is not None:
            title = (f"{name}\nGCI$_{{21}}$ = {100 * gci:.2f} %  "
                     f"(p = {p:.2f}, {record['regime']})")
        else:
            title = (f"{name}\nno GCI ({record['regime']}, "
                     f"p = {p if p is not None else 'n/a'})")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.3)
    fig.suptitle("DEM broken-ice direct navigation, V = 3 m/s, h = 0.3 m: "
                 "three-axis refinement (fine $\\to$ coarse)", y=1.02)
    fig.tight_layout()
    paths["convergence"] = out / "fig_convergence.png"
    fig.savefig(paths["convergence"], dpi=100, bbox_inches="tight")
    plt.close(fig)

    # -- base-case time series ----------------------------------------------
    base = results["time_step_medium"]
    series = base["series"]
    t = [r["time_s"] for r in series]
    f = [r["resistance_kN"] for r in series]
    w0, w1 = base["steady_window_s"]
    fig, ax = plt.subplots(figsize=(9.0, 4.0))
    ax.plot(t, f, lw=0.8, color="tab:blue")
    ax.axvspan(w0, w1, color="tab:green", alpha=0.15, label="steady window")
    ax.axhline(base["mean_kN"], color="tab:red", ls=":",
               label=f"mean = {base['mean_kN']:.1f} kN")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("R_ice [kN]")
    ax.set_title("Base case (d = 10 m, dt = 4 ms, W = 100 m): "
                 "instantaneous ice resistance")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    paths["timeseries"] = out / "fig_timeseries.png"
    fig.savefig(paths["timeseries"], dpi=100, bbox_inches="tight")
    plt.close(fig)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--out", type=Path, default=ARTIFACT_DIR)
    parser.add_argument("--reuse", type=Path, default=None,
                        help="reuse cases.json of an earlier run")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    if args.reuse is not None:
        results = json.loads(Path(args.reuse).read_text())
        print(f"reused {len(results)} cases from {args.reuse}", flush=True)
    else:
        t0 = time.time()
        results = run_study(args.jobs, progress=lambda m: print("  " + m, flush=True))
        print(f"study wall time: {time.time() - t0:.0f} s", flush=True)

    # per-axis GCI
    axes: dict[str, dict] = {}
    for name, (ratio, levels) in AXES.items():
        axis_levels = [
            AxisLevel(label=level,
                      value=AXIS_VALUES[name][level],
                      resistance_kN=results[f"{name}_{level}"]["mean_kN"],
                      sem_kN=results[f"{name}_{level}"]["sem_kN"],
                      steps=results[f"{name}_{level}"]["steps"],
                      wall_time_s=results[f"{name}_{level}"]["wall_time_s"],
                      spec=results[f"{name}_{level}"]["spec"])
            for level in ("fine", "medium", "coarse")
        ]
        axes[name] = axis_gci(axis_levels, ratio)

    verdict = study_verdict(axes)
    base = results["time_step_medium"]
    summary = {
        "case": BASE.as_dict(),
        "ledger_sha256": ledger_sha256(),
        "base_resistance_kN": base["mean_kN"],
        "base_sem_kN": base["sem_kN"],
        "base_uncertainty_kN": math.hypot(
            (axes["particle_diameter"]["gci_fine"] or 0.0) * base["mean_kN"],
            2.0 * base["sem_kN"]),
        "axes": axes,
        "verdict": verdict,
        "total_wall_time_s": sum(results[k]["wall_time_s"] for k in results),
    }

    (args.out / "cases.json").write_text(json.dumps(results, indent=1))
    (args.out / "gci.json").write_text(json.dumps(
        {k: v for k, v in summary.items() if k != "axes"}, indent=1))
    (args.out / "gci_axes.json").write_text(json.dumps(axes, indent=1))
    (args.out / "verdict.json").write_text(json.dumps(verdict, indent=1))

    figures = {}
    if not args.no_figures:
        try:
            figures = make_figures(results, axes, args.out)
        except Exception as exc:  # pragma: no cover - plotting is optional
            print(f"figure generation failed: {exc}", flush=True)

    print(json.dumps({
        "base_kN": round(base["mean_kN"], 2),
        "verdict": verdict["verdict"],
        "axes": {n: {"gci_fine": (round(100 * a["gci_fine"], 3)
                                 if a["gci_fine"] is not None else None),
                     "order": (round(a["order"], 3) if a["order"] is not None
                               else None),
                     "converged": a["converged"],
                     "factor": a["refinement_factor_needed"]}
                 for n, a in axes.items()},
        "artifacts": str(args.out),
        "figures": {k: str(v) for k, v in figures.items()},
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
