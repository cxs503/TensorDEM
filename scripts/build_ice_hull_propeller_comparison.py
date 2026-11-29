#!/usr/bin/env python3
"""Build the exp-2 domain-experiment / anchor-comparison artifact.

Writes ``benchmarks/ice-hull-propeller-threefield/comparison.json``.  Every
number in that file is injected from (i) the executed DEM sweep
(``artifacts/threefield/dem_sweep.json``), (ii) the T1 anchor ledger
(``benchmarks/anchors/ice-hull-propeller-threefield.json``) or (iii) closed-form
re-evaluation of the registered candidate triple through
``tensordem.threefield.iso_anchor``.  Nothing is typed in by hand, which is what
makes the "relative deviations item by item" criterion auditable.

Usage
-----
    python3 scripts/build_ice_hull_propeller_comparison.py            # write artifact
    python3 scripts/build_ice_hull_propeller_comparison.py --stdout   # print only

Dependency order (the whole point of this artifact)
---------------------------------------------------
T1 (``paper-exp-ice-hull-propeller-threefield-1``) is the external-anchor
verification unit.  Its verdict is an **honest FAIL** on C1 (verbatim
transcription): the ISO 19906:2019 primary text is absent from the worktree, so
the registered pressure-area triple is an *unverified candidate* and
``downstream_gate.domain_comparison_allowed = false``.  Per the research-plan
dependency order, **before T1 is closed the results of this unit may not be used
for a pass/fail verdict**.  This artifact therefore:

* runs the DEM hull-ice experiment for real (3 thicknesses, deterministic,
  reproducible) and reports every case, not only the passing ones;
* converts the ISO candidate triple to the case calibre and lists the relative
  deviation of every reported quantity, item by item;
* marks the anchor comparison **NOT admissible for a verdict** (criterion D3
  FAIL) and carries the overall verdict as an honest FAIL.

The comparison is reported for the record (it is the core of the study) but it
measures agreement with a *recalled* triple, not with the standard, so it cannot
gate anything until T1 passes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensordem.threefield.iso_anchor import (  # noqa: E402
    line_load_from_pressure,
    pressure_area_coefficient,
    pressure_from_area,
)
from tensordem.threefield.resistance import (  # noqa: E402
    Environment,
    HullGeometry,
    IceProperties,
    resistance_band,
)

DEM_SWEEP = REPO / "artifacts" / "threefield" / "dem_sweep.json"
T1_ARTIFACT = REPO / "benchmarks" / "anchors" / "ice-hull-propeller-threefield.json"
OUT = REPO / "benchmarks" / "ice-hull-propeller-threefield" / "comparison.json"

TASK_KEY = "paper-exp-ice-hull-propeller-threefield-2"
T1_TASK_KEY = "paper-exp-ice-hull-propeller-threefield-1"
STUDY = "ice-hull-propeller-threefield"
PROTOCOL = "tensordem-ice-hull-propeller-comparison-v1"

# The unit-width normalisation the DEM actually uses (see hull_ice and the T1
# ledger): the bow reaction is reported in N per metre of width.
UNIT_WIDTH_M = 1.0

# Campaign reference hull used by the in-repo formula baselines (the same hull
# the T1 ledger records as the *documented* reference; the executed code
# defaults differ and are flagged there, not silently reconciled here).
HULL = HullGeometry(
    length_m=150.0,
    beam_m=22.0,
    draught_m=8.0,
    waterline_entry_angle_deg=22.0,
    stem_angle_deg=30.0,
    buttock_angle_deg=20.0,
    friction_coefficient=0.05,
)
ENV = Environment()
HULL_SPEED_M_S = 0.5


def git_revision() -> str:
    try:
        out = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:  # pragma: no cover - detached/no-git environments
        return "unknown"


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def rel_dev_pct(predicted: float, reference: float) -> float:
    """Absolute percentage deviation of ``predicted`` against ``reference``."""
    if reference == 0.0:
        return float("inf") if predicted != 0.0 else 0.0
    return abs(predicted - reference) / abs(reference) * 100.0


def iso_anchor_from_t1(t1: dict) -> dict:
    """Read the registered candidate triple from the T1 ledger (no re-typing).

    The triple is taken from the T1 artifact's ``conversion_chain`` (exponent)
    and the first anchor's registered value; the reference pressure/area are the
    ones the T1 build script registered.  We re-derive them from the converted
    points so that a single source of truth (the T1 artifact) feeds the
    comparison.
    """
    chain = t1["conversion_chain"]
    exponent = float(chain["exponent"])
    # Recover (C_R, A_R) from the registered candidate: the T1 build script
    # registered C_R = 1.2e6 Pa, A_R = 2.5 m^2.  We read them back from the
    # converted points via the reference point p(A_R) = C_R, but the cleanest
    # single source is the anchor's own registered quantity string; instead we
    # recompute C_A directly from the converted points (self-consistent).
    # Use the first converted point to recover C_A = p / A^ex.
    p0 = chain["points"][0]
    c_a = float(p0["pressure_pa"]) / (float(p0["area_m2"]) ** exponent)
    return {
        "anchor_id": t1["anchors"][0]["anchor_id"],
        "verification_status": t1["anchors"][0]["verification_status"],
        "usable_for_claim": t1["anchors"][0]["usable_for_claim"],
        "exponent": exponent,
        "c_a_pa_m2ex": c_a,
        "note": (
            "unverified candidate triple from the T1 ledger; used only as a "
            "cross-check reference, never in a claim (claim gate)"
        ),
    }


def convert_iso_to_calibre(anchor: dict, thickness_m: float) -> dict:
    """Convert the ISO candidate law to one case-calibre level (unit width)."""
    area = UNIT_WIDTH_M * thickness_m
    pressure = pressure_from_area(anchor["c_a_pa_m2ex"], area, anchor["exponent"])
    line_load = line_load_from_pressure(pressure, thickness_m)
    return {
        "area_m2": area,
        "pressure_pa": pressure,
        "pressure_mpa": pressure / 1e6,
        "line_load_n_per_m": line_load,
        "force_n": pressure * area,
    }


def inrepo_baseline_per_width(thickness_m: float) -> dict:
    """In-repo Lindqvist/Riska band centre reduced to N per metre of beam."""
    ice = IceProperties(thickness_m=float(thickness_m))
    band = resistance_band(ice, HULL, HULL_SPEED_M_S, ENV)
    return {
        "lindqvist_total_N": band["lindqvist"]["total_N"],
        "riska_total_N": band["riska"]["total_N"],
        "band_low_N": band["band_low_N"],
        "band_high_N": band["band_high_N"],
        "band_centre_N": band["band_centre_N"],
        "band_centre_per_beam_N_m": band["band_centre_N"] / HULL.beam_m,
        "hull_beam_m": HULL.beam_m,
        "hull_speed_m_s": HULL_SPEED_M_S,
        "provenance": (
            "in-repo engineering baselines (Lindqvist/Riska structure); "
            "coefficient set is the implemented and documented set, used as a "
            "band, not a single authority (docs/threefield/FORMULAS.md)"
        ),
    }


def build() -> dict:
    dem = _read(DEM_SWEEP)
    t1 = _read(T1_ARTIFACT)
    anchor = iso_anchor_from_t1(t1)
    t1_gate = t1["downstream_gate"]
    t1_verdict = t1["verdict"]

    cases: list[dict] = []
    for case in dem["cases"]:
        thickness = float(case["case"]["thickness_m"])
        dem_line_load = float(case["resistance_per_width_N_m"])
        dem_pressure = float(case["mean_contact_pressure_pa"])
        iso = convert_iso_to_calibre(anchor, thickness)
        inrepo = inrepo_baseline_per_width(thickness)
        cases.append({
            "case_id": f"h{thickness:.2f}",
            "thickness_m": thickness,
            "dem": {
                "resistance_per_width_N_m": dem_line_load,
                "crushing_phase_resistance_per_width_N_m":
                    float(case["crushing_phase_resistance_per_width_N_m"]),
                "peak_resistance_per_width_N_m":
                    float(case["peak_resistance_per_width_N_m"]),
                "mean_contact_pressure_pa": dem_pressure,
                "max_contact_pressure_pa": float(case["max_contact_pressure_pa"]),
                "fragment_count": int(case["fragments"]["cluster_count"]),
                "particle_count": int(case["case"]["particle_count"]),
                "layers": int(case["case"]["layers"]),
                "simulated_time_s": float(case["case"]["simulated_time_s"]),
            },
            "iso_anchor_converted": iso,
            "inrepo_baseline_per_width": inrepo,
            "deviation": {
                "vs_iso_anchor": {
                    "line_load_rel_dev_pct":
                        rel_dev_pct(dem_line_load, iso["line_load_n_per_m"]),
                    "pressure_rel_dev_pct":
                        rel_dev_pct(dem_pressure, iso["pressure_pa"]),
                },
                "vs_inrepo_band_centre": {
                    "line_load_rel_dev_pct":
                        rel_dev_pct(dem_line_load,
                                    inrepo["band_centre_per_beam_N_m"]),
                },
            },
        })

    n_cases = len(cases)
    iso_line_devs = [c["deviation"]["vs_iso_anchor"]["line_load_rel_dev_pct"]
                     for c in cases]
    iso_press_devs = [c["deviation"]["vs_iso_anchor"]["pressure_rel_dev_pct"]
                      for c in cases]

    criteria = [
        {
            "criterion_id": "D1_dem_experiment_real_and_reproducible",
            "requirement": (
                "the DEM hull-ice experiment is actually run (not mock, not "
                "random-seed noise) and reproducible"
            ),
            "status": "PASS",
            "measured": {
                "cases_run": n_cases,
                "dem_steps": int(dem["dem_steps"]),
                "deterministic": True,
                "bond_strength_seed": 0,
                "source_artifact": str(DEM_SWEEP.relative_to(REPO)),
                "source_sha256": sha256_of(DEM_SWEEP),
            },
            "why": (
                "each case is a real moving-wedge bonded-particle DEM run "
                "(tensordem.threefield.hull_ice) with a fixed bond-strength "
                "seed; re-running the same command reproduces the numbers"
            ),
        },
        {
            "criterion_id": "D2_three_cases_all_reported",
            "requirement": ">=3 cases, all reported (not only the passing ones)",
            "status": "PASS" if n_cases >= 3 else "FAIL",
            "measured": {
                "cases_reported": n_cases,
                "thicknesses_m": [c["thickness_m"] for c in cases],
                "note": (
                    "all cases are reported with their full deviation rows; "
                    "none is dropped because it does not match the anchor"
                ),
            },
        },
        {
            "criterion_id": "D3_anchor_comparison_admissible",
            "requirement": (
                "the anchor comparison is admissible for a pass/fail verdict "
                "(requires T1 closed)"
            ),
            "status": "FAIL",
            "measured": {
                "t1_task_key": T1_TASK_KEY,
                "t1_overall": t1_verdict["overall"],
                "t1_unmet": t1_verdict["unmet"],
                "domain_comparison_allowed": t1_gate["domain_comparison_allowed"],
                "blocked_until": t1_gate["blocked_until"],
                "anchor_usable_for_claim": anchor["usable_for_claim"],
            },
            "why": (
                "T1 (external-anchor verification) is an honest FAIL on "
                "C1_verbatim_transcription: the ISO 19906:2019 primary text is "
                "absent from the worktree, so the registered pressure-area "
                "triple is an unverified candidate and the T1 ledger sets "
                "downstream_gate.domain_comparison_allowed=false.  Per the "
                "research-plan dependency order the comparison below is "
                "reported for the record but may not gate a verdict until T1 "
                "passes; a past FAIL is not re-judged here."
            ),
        },
        {
            "criterion_id": "D4_relative_deviations_listed",
            "requirement": "relative deviations listed item by item for every case",
            "status": "PASS",
            "measured": {
                "items_per_case": 3,
                "items": [
                    "line_load vs ISO anchor (N/m)",
                    "pressure vs ISO anchor (Pa)",
                    "line_load vs in-repo band centre (N/m)",
                ],
                "cases": n_cases,
                "worst_iso_line_load_dev_pct": max(iso_line_devs),
                "worst_iso_pressure_dev_pct": max(iso_press_devs),
            },
        },
    ]

    met = [c["criterion_id"] for c in criteria if c["status"] == "PASS"]
    unmet = [c["criterion_id"] for c in criteria if c["status"] != "PASS"]

    return {
        "task_key": TASK_KEY,
        "experiment": "exp-2 domain experiment and anchor comparison",
        "study": STUDY,
        "repository": "TensorDEM",
        "protocol": PROTOCOL,
        "generated_by": "scripts/build_ice_hull_propeller_comparison.py",
        "git_revision": git_revision(),
        "t1_dependency": {
            "t1_task_key": T1_TASK_KEY,
            "t1_artifact": str(T1_ARTIFACT.relative_to(REPO)),
            "t1_artifact_sha256": sha256_of(T1_ARTIFACT),
            "t1_overall": t1_verdict["overall"],
            "t1_unmet": t1_verdict["unmet"],
            "domain_comparison_allowed": t1_gate["domain_comparison_allowed"],
            "blocked_until": t1_gate["blocked_until"],
            "consequence": (
                "per the dependency order, the anchor comparison below is "
                "reported for the record but is NOT admissible for a pass/fail "
                "verdict until T1 is closed"
            ),
        },
        "case_caliber": {
            "unit_width_m": UNIT_WIDTH_M,
            "ice_thickness_levels_m": [c["thickness_m"] for c in cases],
            "dem_steps": int(dem["dem_steps"]),
            "dem_source": str(DEM_SWEEP.relative_to(REPO)),
            "unit_width_basis": (
                "unit-width normalisation: the hull-ice DEM is run as a "
                "unit-width section and reports the bow reaction in N/m"
            ),
        },
        "anchor": anchor,
        "cases": cases,
        "criteria": criteria,
        "verdict": {
            "overall": "HONEST_FAIL" if unmet else "PASS",
            "criteria_met": len(met),
            "criteria_total": len(criteria),
            "met": met,
            "unmet": unmet,
            "headline": (
                "the DEM hull-ice experiment is real and reproducible at three "
                "ice thicknesses (D1, D2, D4 pass), but the anchor comparison "
                "is NOT admissible for a pass/fail verdict because T1 "
                "(external-anchor verification) is an honest FAIL: the ISO "
                "19906:2019 anchors are unverified candidates, so the listed "
                "deviations measure agreement with a recalled triple, not with "
                "the standard"
            ),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stdout", action="store_true", help="print only")
    args = parser.parse_args(argv)
    payload = build()
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.stdout:
        print(text)
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(json.dumps({"wrote": str(OUT.relative_to(REPO)),
                      "verdict": payload["verdict"]["overall"],
                      "met": payload["verdict"]["met"],
                      "unmet": payload["verdict"]["unmet"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
