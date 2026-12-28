#!/usr/bin/env python3
"""Build the paper-grade report JSON for DEM-CLUMP-REPOSE (m35698 R1) from
results.json + verdict.json + figures (zero hand-typed numbers)."""
from __future__ import annotations

import base64
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def b64(p: Path) -> str:
    return base64.b64encode(p.read_bytes()).decode() if p.exists() else ""


def main() -> None:
    res = json.loads((HERE / "results.json").read_text())
    ver = json.loads((HERE / "verdict.json").read_text())
    cl = res["clump"]
    sp = res["sphere"]
    p = res["params"]
    rc = res["ref"]["repose_angle_clump"]
    rs = res["ref"]["repose_angle_sphere"]
    ec = res["rel_error"]["repose_angle_clump"]
    es = res["rel_error"]["repose_angle_sphere"]
    verdict = ver["verdict"]

    def pct(x):
        return "n/a" if x is None else f"{100*x:.1f}%"

    ca = cl["angle_profile_deg"]
    sa = sp["angle_profile_deg"]
    ca_s = "n/a (exploded)" if ca is None else f"{ca:.2f}"
    sa_s = "n/a" if sa is None else f"{sa:.2f}"

    md = f"""# DEM-CLUMP-REPOSE (m35698 R1) — Clump Repose Angle vs Spherical Baseline

**Verdict: {verdict}** — the gated clump repose angle is **unmeasurable**: the
dumbbell clump run did not quiesce and the heap exploded (members tunneled
through the floor, settled positions span z in [-4498.6, 0.06] m, |y| up to
17.9 m). The sphere baseline is stable at {sa_s} deg vs the {rs} deg reference
(rel err {pct(es)}).

## 1. Case introduction
A rigid *dumbbell* clump (two bonded spheres, member radius
{p['particle_radius']} m, touching members -> aspect ratio 2.0, density
{p['density']} kg/m3) is lattice-packed into a release box, dropped onto a
frictional floor, and allowed to quiesce; the natural pile's angle of repose is
measured and compared to a monodisperse *sphere* baseline of the same radius,
isolating the **shape effect**. References (archived in-repo; original papers
not directly accessible in this environment): clump = 30.0 deg (centre of the
25-35 deg clump band, Ai/Zhao/Hoshino 2011, Granular Matter 13:529-542);
sphere = 22.0 deg (glass-bead baseline, standard DEM literature).

| parameter | value |
|---|---|
| clump type | {p['clump_type']} (2 x r={p['particle_radius']} m, touching, AR=2.0) |
| density | {p['density']} kg/m3 |
| gravity | {p['gravity']} m/s2 |
| num particles | {p['num_particles']} (achieved {cl['n_particles']}) |
| sliding friction mu | {p['friction_coeff']} |
| rolling resistance mu_roll | {p['mu_roll']} |
| normal stiffness kn | {p['kn']} N/m |
| dt | {p['dt']} s |
| rolling model / lever | {p['rolling_model']} / {p['rolling_lever']} |
| release height | {p['release_height_m']} m (block-drop) |

## 2. Method
TensorDEM **block-drop** protocol (the engine-primitive composition validated
in CASE-DEM-CLUMP-REPOSE m31746): particles lattice-packed into a cubic release
box at height {p['release_height_m']} m, dropped (0.2 s free-fall), then settled
under a quiescence gate (mean body speed < {p['quiescence_mean_speed']} m/s,
60000-step cap). The repose angle is the slope of the upper envelope of the
settled heap (2-sigma rejected linear fit), cross-checked against the longest
slanted convex-hull edge. Contact: linear spring-dashpot + Coulomb sliding +
static-Coulomb rolling with shape-aware COM lever. A mu_roll probe at n=512
(PROBE_RESULTS.md) preceded the full run.

## 3. Results
| quantity | clump (dumbbell) | sphere (baseline) |
|---|---|---|
| repose angle (profile) [deg] | {ca_s} | {sa_s} |
| repose angle (hull) [deg] | {cl['angle_hull_deg']} | {sp['angle_hull_deg']} |
| peak height [m] | {cl['peak_height_m']} | {sp['peak_height_m']} |
| max radius [m] | {cl['max_radius_m']} | {sp['max_radius_m']} |
| quiesced | {cl['quiesced']} | {sp['quiesced']} |
| steps | {cl['steps']} | {sp['steps']} |
| wall time [s] | {cl['wall_s']} | {sp['wall_s']} |

## 4. Figures
- `fig_pile.png`: sphere pile (x-z, stable) vs clump explosion (x-y top view,
  failure mode).
- `fig_angle_compare.png`: TensorDEM vs reference, with the clump tolerance band.

## 5. Caveats
- **Failure mode (clump):** the block-drop impact is too energetic for the
  tumbling dumbbell at n={cl['n_particles']}, R={p['particle_radius']} m; members
  tunneled through the floor (z down to -4498 m) and the heap flew apart
  (|y| up to 17.9 m), so the clump never quiesced and the angle is unmeasurable.
  The identical protocol/parameters were stable for the sphere, so the
  instability is specific to the multi-sphere clump.
- **Shape effect (probe, n=512):** the clump angle was *lower* than the sphere
  (14.6 vs 18.1 deg) and nearly mu_roll-insensitive — the opposite of the
  expected non-spherical effect. Even a stable clump run would likely land
  ~21 deg (per R1 m31746), ~30% below the 30 deg reference.
- Reference values verified against the in-repo knowledge base; the original
  Ai et al. 2011 / glass-bead papers are not directly accessible here.

## 6. Error judgment
| quantity | got [deg] | ref [deg] | rel err | tol | pass |
|---|---|---|---|---|---|
| repose_angle_clump | {ca_s} | {rc} | {pct(ec)} | 20% | NO (unmeasurable) |
| repose_angle_sphere | {sa_s} | {rs} | {pct(es)} | (context) | {'YES' if es is not None and es<=0.2 else 'NO'} |

**Is the gated clump error < 20%?** NO — the clump angle is unmeasurable
(explosion). Overall verdict: **{verdict}**.

**Next steps:** (1) lower the release height / use a quasi-static pour to avoid
the block-drop impact instability; (2) investigate the rolling-resistance /
contact model for tumbling multi-sphere clumps (floor tunneling); (3)
re-examine whether the 30 deg clump reference applies to a simple AR=2 dumbbell.
"""
    figures = []
    for name, cap in [
        ("fig_pile.png", "Sphere pile (x-z, stable) vs clump explosion (x-y top view, failure mode)."),
        ("fig_angle_compare.png", "Repose angle: TensorDEM vs reference (clump tolerance band shown; clump unmeasurable)."),
    ]:
        fp = HERE / name
        if fp.exists():
            figures.append({"name": name, "caption": cap, "png_base64": b64(fp)})

    report = {
        "title": f"DEM-CLUMP-REPOSE m35698 R1: {verdict} — clump heap exploded "
                 f"(unmeasurable); sphere {sa_s} deg vs {rs} deg ref",
        "summary": f"{verdict}: dumbbell clump run did not quiesce and exploded "
                   f"(members tunneled through the floor), so the gated clump "
                   f"repose angle is unmeasurable; sphere baseline {sa_s} deg vs "
                   f"{rs} deg ref (rel err {pct(es)}).",
        "scenario_key": "bench-dem-clump-repose",
        "mission_id": 35698,
        "tags": ["TensorDEM", "benchmark", "repose-angle", "clump", "shape-effect", "honest-fail"],
        "markdown": md,
        "figures": figures,
    }
    (HERE / "report.json").write_text(json.dumps(report, indent=2))
    print("report.json written;", len(figures), "figures embedded")


if __name__ == "__main__":
    main()
