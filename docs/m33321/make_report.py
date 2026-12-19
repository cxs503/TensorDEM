#!/usr/bin/env python3
"""Build and post the paper-style m33321 report from machine-readable artifacts."""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import pathlib
import urllib.request

from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "m33321"
ART = ROOT / "artifacts" / "DEM-VIBRATING-BED-CONVECTION"
BENCH = ROOT / "benchmarks" / "DEM-VIBRATING-BED-CONVECTION"


def load(path: pathlib.Path):
    return json.loads(path.read_text())


def png_base64(path: pathlib.Path, max_width: int = 800) -> str:
    """Return a compact PNG payload to stay below the report API size trap."""
    image = Image.open(path).convert("RGB")
    if image.width > max_width:
        image = image.resize(
            (max_width, round(image.height * max_width / image.width)),
            Image.Resampling.LANCZOS,
        )
    # Report images are illustrative; 128-colour palette PNGs preserve the
    # curves and field while keeping the complete POST well below 250 KB.
    image = image.quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    result = load(ART / "results.json")
    verdict = load(BENCH / "verdict.json")
    doi = load(DOC / "evidence" / "reference_doi_check.json")
    probes = [load(p) for p in sorted((DOC / "evidence" / "probes").glob("*.json"))]
    r = result["results"]
    p = result["params"]
    passed = verdict["verdict"] == "PASS"
    rel_error = float(r["rel_error"])
    under_3 = rel_error < 0.03

    probe_rows = []
    for q in probes:
        if "v_conv" not in q:
            continue
        label = q.get("mode", q.get("model", "probe"))
        if q.get("job_id") == "cj13394":
            label += " high-Gamma"
        elif q.get("job_id") == "cj13432":
            label += " high-Gamma"
        probe_rows.append(
            f"| {q.get('job_id', '-')} | {label} | {q.get('n', '-')} | {q.get('gamma', float('nan')):.3f} | "
            f"{q.get('mu_rolling', '-')} | {q['v_conv']:.6g} | {q.get('coherent_roll_amp', float('nan')):.6g} |"
        )

    params_table = "\n".join(
        [
            "| parameter | value | unit |",
            "|---|---:|---|",
            f"| particles | {p['n_particles']} | - |",
            f"| box | {p['box_m']} | m |",
            f"| radius | {p['radius_m']} | m |",
            f"| amplitude A | {p['A_m']} | m |",
            f"| angular frequency omega | {p['omega_rad_per_s']} | rad/s |",
            f"| Froude number Fr | {p['fr']:.6f} | - |",
            f"| gravity | {p['g_m_per_s2']} | m/s^2 |",
            f"| dt | {p['dt_s']} | s |",
            f"| end time | {p['t_end_s']} | s |",
            f"| settle time | {p['t_settle_s']} | s |",
            f"| friction mu | {p['mu']} | - |",
            f"| restitution | {p['restitution']} | - |",
            f"| damping zeta | {p['zeta']:.9f} | - |",
            f"| rolling resistance | {p['mu_rolling']} | - |",
            f"| normal stiffness kn | {p['kn']} | N/m |",
        ]
    )

    result_table = "\n".join(
        [
            "| quantity | reference | DEM | relative error | 30% gate | <3% |",
            "|---|---:|---:|---:|:---:|:---:|",
            f"| convection_roll_velocity | {r['v_conv_ref']:.6f} m/s | {r['v_conv_got']:.9g} m/s | "
            f"{rel_error * 100:.3f}% | {'PASS' if rel_error <= 0.30 else 'FAIL'} | {'YES' if under_3 else 'NO'} |",
            f"| coherent roll amplitude (diagnostic) | - | {r['coherent_roll_amp']:.9g} m/s | - | - | - |",
            f"| max observed horizontal speed (diagnostic) | - | {r['max_vx_observed']:.9g} m/s | - | - | - |",
        ]
    )

    failure_block = ""
    next_step = ""
    if not passed:
        failure_block = (
            f"\n**fail_stage:** `{verdict.get('fail_stage', 'convection_roll_velocity')}`\n"
            f"**failure_reason:** {verdict.get('failure_reason', 'outside the predeclared tolerance')}\n"
        )
        next_step = (
            "\n**Next round:** do not tune the solver to the 0.07 m/s number. First repair the benchmark "
            "reference: provide the correct convection paper/DOI and a regime-consistent value at "
            "`Fr=0.204`, or change the registered case to a fluidised `Fr>1` workload with an "
            "independently verified reference. Preserve this R3 run as the honest baseline.\n"
        )

    markdown = f"""# {verdict["verdict"]} — DEM-VIBRATING-BED-CONVECTION R3 (m33321)

## 1. Case introduction and reference

A quasi-2-D bed of frictional discs is driven vertically by a kinematic floor.
The registered quantity is the convection-roll velocity at
`Fr = omega^2 A / g = {p["fr"]:.6f}`. The reference is `0.07 m/s`, described in
the case as `0.3*sqrt(g*A)` with `sqrt(g*A) = {p["v_scale_sqrt_gA"]:.6f} m/s`.

**Reference audit.** The case cites Tanaka & Tsukamoto, PRL 87 (2001) 194301.
Crossref resolves `{doi["doi"]}` to **{doi["title"][0]}** by
Quintanilla, Valverde, Castellanos and Viturro, not a granular-convection
paper. The numeric `0.07 m/s` is therefore retained unchanged as the registered
reference, but treated as an unverified order-of-magnitude heuristic.

{params_table}

## 2. Method, implementation, and predeclared design

The R3 implementation uses the validated `BidisperseBed` fast path of
`DiskSystem`. The following implementation defects were corrected:

1. the benchmark now applies a **kinematic base displacement**
   `y=A*sin(omega*t)` instead of an oscillatory velocity on a stationary wall;
2. case-spec restitution `e=0.5` is mapped to `zeta={p["zeta"]:.9f}` with the
   repository's closed-form relation;
3. wall tangential/rolling memory is keyed by physical `(disk, segment)`
   identity rather than contact-list order;
4. the driven-base velocity is masked off stationary side-wall contacts, and
   containment follows the current base height.

The bed starts from a deterministic slightly under-packed hexagonal lattice,
relaxes for {p["t_settle_s"]} s, and is then vibrated for
{p["t_end_s"] - p["t_settle_s"]} s. The primary metric is the time-averaged mean
`|v_x|` over the last 50% of the vibration phase. The x-binned mean-`v_x`
amplitude is recorded as a coherent-roll diagnostic; it is not silently
substituted for the registered metric.

**Predeclared decision rule:** PASS iff `0.049 <= v_conv <= 0.091 m/s`
(relative error <=30%). Controls: R2 velocity-only baseline, moving-all-walls,
750 vs 1500 particles, rolling resistance 0 vs 0.05, and a positive fluidisation
control at `Fr=1.223`. The full registered 1500-particle, 10 s case is the
deciding workload. No reference or tolerance was changed after seeing results.
The full design and hypothesis history are in `docs/m33321/experimental_design.md`.

**Verification.** `PYTHONPATH=src pytest -q tests/test_segregation_bed.py tests/test_dem_vibrating_bed_convection_r3.py tests/test_granular2d_wall_velocity.py tests/test_granular2d_wall_tangential_memory.py` -> 18 passed. Broader segregation checks -> 28 + 26 + 19 passed. The R3 benchmark regression suite fails 4/4 against the R2 script and passes 4/4 after the fix; logs are in `docs/m33321/evidence/`.

## 3. Numerical results

{result_table}

The full run used {r["n_samples"]} steady-window samples. Wall time was
{r["wall_time_s"]:.1f} s. The final bed y-range was
[{r["bed_y_range_final"][0]:.6g}, {r["bed_y_range_final"][1]:.6g}] m.

### Controlled sensitivity probes

| job | model/control | N | Fr | mu_roll | v_conv [m/s] | coherent amp [m/s] |
|---|---|---:|---:|---:|---:|---:|
{chr(10).join(probe_rows)}

The `Fr=0.204` probes remain orders of magnitude below the reference for both
mean speed and coherent amplitude. Increasing `Fr` to 1.223 produces clear
fluidisation and horizontal motion, confirming that the solver is not simply
frozen; it does not support the registered 0.07 m/s value at `Fr=0.204`.

## 4. Figures

Embedded figures:

- `fig_velocity_history.png` — steady-window horizontal velocity history and
  reference scale;
- `fig_particle_field.png` — final particle field coloured by horizontal
  velocity;
- `fig_vconv_compare.png` — DEM value versus the unchanged reference and the
  predeclared PASS band.

## 5. Notes, failure modes, and scope

- R2's stationary-wall velocity condition was physically incorrect and is now
  rejected by regression tests.
- The fast bed path had three independent driven-floor defects: unstable wall
  contact keys, base velocity leaking onto stationary side walls, and a fixed
  `y=0` containment floor. Each has a before-fails/after-passes unit test.
- A sparse-gas initial condition caused high-energy settling impacts; the final
  benchmark uses a packed bed and records that choice.
- `Fr=0.204<1` is a non-fluidised regime. The reference citation is mismatched,
  and the 0.3 scaling coefficient is not independently verified.
- This is a quasi-2-D driven-floor model, not a calibrated 3-D material model.
- Ecosystem friction: the knowledge engine was offline; direct read-only SQL
  access to knowledge/OSS ledgers was permission-denied; heavy runs were
  submitted to `cluster_queue` without selecting nodes.

## 6. Error judgment and conclusion

**Is the key error <3%? {"YES" if under_3 else "NO"}.** The measured relative
error is **{rel_error * 100:.3f}%**, against the benchmark's predeclared 30%
tolerance. The verdict is **{verdict["verdict"]}**.
{failure_block}{next_step}
Artifacts: `benchmarks/DEM-VIBRATING-BED-CONVECTION/verdict.json`,
`artifacts/DEM-VIBRATING-BED-CONVECTION/results.json`,
`artifacts/DEM-VIBRATING-BED-CONVECTION/final_state.npz`, and
`docs/m33321/evidence/`.
"""

    (DOC / "report.md").write_text(markdown)
    figures = []
    for name, caption in [
        (
            "fig_velocity_history.png",
            "Steady-window horizontal velocity history and reference scale",
        ),
        (
            "fig_particle_field.png",
            "Final particle field coloured by horizontal velocity",
        ),
        (
            "fig_vconv_compare.png",
            "DEM convection velocity versus unchanged reference and PASS band",
        ),
    ]:
        path = ART / name
        if path.exists():
            figures.append(
                {"name": name, "caption": caption, "png_base64": png_base64(path)}
            )

    payload = {
        "title": f"{verdict['verdict']} — DEM-VIBRATING-BED-CONVECTION R3 (m33321)",
        "summary": (
            f"{verdict['verdict']}: corrected TensorDEM driven-floor solver and benchmark; "
            f"v_conv={r['v_conv_got']:.6g} m/s vs ref 0.07 m/s, rel_error={rel_error * 100:.2f}%. "
            "Reference DOI audit found a citation mismatch."
        )[:500],
        "scenario_key": "DEM-VIBRATING-BED-CONVECTION",
        "mission_id": 33321,
        "tags": [
            "TensorDEM",
            "benchmark",
            "granular",
            "convection",
            "R3",
            verdict["verdict"],
        ],
        "markdown": markdown,
        "figures": figures,
    }
    encoded = json.dumps(payload).encode()
    pathlib.Path("/tmp/report.json").write_bytes(encoded)
    print(f"report payload bytes={len(encoded)} figures={len(figures)}")
    if len(encoded) > 240_000:
        raise RuntimeError("report payload exceeds the 240 KB safety margin")
    if args.dry_run:
        print("dry run: report not posted")
        return

    api = os.environ["TENSOR_API_BASE"].rstrip("/")
    login_request = urllib.request.Request(
        api + "/login",
        data=json.dumps(
            {
                "username": os.environ["TENSOR_AGENT_USER"],
                "password": os.environ["TENSOR_AGENT_PASS"],
            }
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    token = json.load(urllib.request.urlopen(login_request, timeout=15))["access_token"]
    request = urllib.request.Request(
        api + "/tensor/reports",
        data=encoded,
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + token,
        },
    )
    response = json.load(urllib.request.urlopen(request, timeout=30))
    print(json.dumps(response, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
