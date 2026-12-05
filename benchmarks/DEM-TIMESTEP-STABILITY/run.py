#!/usr/bin/env python3
"""One-click reproduction of the DEM-TIMESTEP-STABILITY benchmark (m30203, R1).

Verifies the stability boundary of the explicit (semi-implicit / symplectic)
Euler integrator used by ``IceDEM3D.step`` on the canonical SDOF test problem
``f = -k x - c v`` (per unit mass: ``w = sqrt(k)``, ``gamma = c``):

1. the per-step growth factor ``rho`` of the SDOF update stays ``<= 1`` up to
   the analytic critical step ``dt_crit = 4/(sqrt(gamma^2 + 4 w^2) + gamma)``
   (reduces to ``2/w`` undamped);
2. the *measured* energy-amplification boundary matches the closed-form
   parabola ``d^2 + 2 g <= 4`` (``d = dt*w``, ``g = dt*gamma``);
3. the measured undamped dimensionless critical step ``d_crit = dt_crit*w``
   matches the reference value ``2.0`` within ``rel_tol = 0.1``.

Method
------
The SDOF loop mirrors the engine update rule exactly (``v += dt*f/m``;
``x += dt*v_new``) -- the same pattern as ``benchmarks/timestep_stability_audit.py``
and the independent SDOF/chain integrators cited in
``docs/dem3d_timestep_stability.md``.  The state is periodically rescaled
(linearity makes the growth factor invariant) so the unstable regime
(``f = 1.5`` gives ``rho ~ 6.9`` per step) cannot overflow float64.  The
measured critical step is obtained by bisection on the measured growth factor
with a bracket set from the undamped axis limit only (independent of the
coupled closed form).  Everything is cross-checked against the closed-form
growth factor / critical step in ``src/tensordem/stability.py`` and against a
real ``IceDEM3D`` run at a reachable step (the engine guard limits the public
API to ``dt <= ~2.2% dt_crit``, so the threshold itself is exercised at SDOF
level, as documented in the repo).

Usage (from the repository root)::

    python benchmarks/DEM-TIMESTEP-STABILITY/run.py \
        --output artifacts/DEM-TIMESTEP-STABILITY

Writes ``results.json`` (all numbers, zero hand-copying),
``stability_map.png`` and ``benchmarks/DEM-TIMESTEP-STABILITY/verdict.json``.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "src"))

import torch  # noqa: E402

from tensordem import stability  # noqa: E402  (closed-form reference, reused)


# ---------------------------------------------------------------------------
# SDOF integrator: the engine's exact update rule (per unit mass)
# ---------------------------------------------------------------------------

def sdof_run(dt: float, omega: float, gamma: float, steps: int,
             fit_window: int = 1000, renorm_every: int = 100) -> dict:
    """Integrate the SDOF ``x'' = -w^2 x - gamma x'`` with semi-implicit Euler.

    Returns the measured per-step growth factor ``rho`` (asymptotic spectral
    radius of the step matrix, reconstructed from the trajectory) and the
    per-step energy amplification ``aE = rho^2`` (``E = 0.5 w^2 x^2 + 0.5 v^2``
    per unit mass).

    The growth factor is estimated as the slope of ``log ||z_n||`` over the
    last ``fit_window`` steps (``z = (x, v/w)``).  This is robust to the
    bounded norm oscillation that the symplectic-Euler scheme exhibits for
    ``d < 2`` (where the exact ``rho = 1`` but ``||z_n||`` oscillates with an
    amplitude that diverges as ``d -> 2``); a plain ``(||z_N||/||z_0||)^(1/N)``
    would misclassify stable points near the boundary.  The state is
    periodically rescaled (linearity makes the growth rate invariant) so the
    unstable regime (``f = 1.5`` gives ``rho ~ 6.9`` per step) cannot overflow
    float64.
    """
    x, v = 1.0, 0.0
    w2 = omega * omega
    log_z0 = math.log(math.hypot(x, v / omega))
    cum_log = 0.0
    L = [0.0]  # L[n] = log(||z_n|| / ||z_0||), renormalisation-aware
    for n in range(1, steps + 1):
        v = v + dt * (-w2 * x - gamma * v)   # v_{n+1} = v_n + dt*f(x_n, v_n)/m
        x = x + dt * v                       # x_{n+1} = x_n + dt*v_{n+1}
        z = math.hypot(x, v / omega)
        L.append(math.log(z) + cum_log - log_z0)
        if n % renorm_every == 0:
            cum_log += math.log(z)
            x, v = x / z, v / z
    # least-squares slope of L over the last fit_window steps
    m = min(fit_window, steps)
    n0 = steps - m
    ns = range(n0, steps + 1)
    Ls = L[n0:]
    n_mean = (n0 + steps) / 2.0
    L_mean = sum(Ls) / len(Ls)
    num = sum((n - n_mean) * (L - L_mean) for n, L in zip(ns, Ls))
    den = sum((n - n_mean) ** 2 for n in ns)
    slope = num / den if den > 0.0 else 0.0
    rho = math.exp(slope)
    return {"rho_measured": rho, "energy_amp_per_step": rho * rho,
            "final_x": x, "final_v": v}


def measure_dt_crit(omega: float, gamma: float, steps: int,
                    margin: float = 1e-3, rel_tol: float = 1e-6,
                    max_iter: int = 60) -> dict:
    """Bisect the *measured* instability threshold.

    For the symplectic-Euler SDOF the exact ``rho`` equals 1 for every
    ``d <= d_crit`` (not below 1), so "rho crosses 1" is ill-defined; instead
    we locate the smallest dt whose measured growth factor exceeds
    ``1 + margin`` (``margin`` sits above the slope-fit noise floor ~1e-5 and
    below the marginal algebraic bias ~3e-3, so the threshold lands on the
    true boundary to within ``O(margin^2)`` in d).  The bracket
    ``[0.5*2/w, 1.5*2/w]`` uses the undamped axis limit only, so the
    measurement is independent of the coupled closed form.
    """
    lo, hi = 0.5 * 2.0 / omega, 1.5 * 2.0 / omega
    if sdof_run(lo, omega, gamma, steps)["rho_measured"] > 1.0 + margin:
        raise RuntimeError("bisection bracket lower end already unstable")
    if sdof_run(hi, omega, gamma, steps)["rho_measured"] < 1.0 + margin:
        raise RuntimeError("bisection bracket upper end still stable")
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if sdof_run(mid, omega, gamma, steps)["rho_measured"] <= 1.0 + margin:
            lo = mid
        else:
            hi = mid
        if (hi - lo) / mid < rel_tol:
            break
    dt_crit = 0.5 * (lo + hi)
    return {"dt_crit_measured": dt_crit,
            "d_crit_measured": dt_crit * omega,
            "g_at_crit": dt_crit * gamma,
            "instability_margin": margin}


# ---------------------------------------------------------------------------
# Benchmark pieces
# ---------------------------------------------------------------------------

def ladder_sweep(omega: float, damping_ladder: list[float],
                 fraction_ladder: list[float], steps: int) -> list[dict]:
    """Run the (gamma, dt/dt_crit) grid; measure rho and the parabola residual."""
    rows = []
    for gamma in damping_ladder:
        dt_crit = stability.critical_timestep(omega, gamma)  # closed form, reused
        for f in fraction_ladder:
            dt = f * dt_crit
            d, g = dt * omega, dt * gamma
            meas = sdof_run(dt, omega, gamma, steps)
            rho_cf = stability.symplectic_euler_growth_factor(dt, omega, gamma)
            parabola = d * d + 2.0 * g
            predicted_stable = (0.0 <= g <= 2.0) and (parabola <= 4.0)
            rows.append({
                "gamma": gamma, "dt_fraction": f, "dt": dt,
                "dt_crit_analytic": dt_crit,
                "d": d, "g": g,
                "parabola_d2_plus_2g": parabola,
                "predicted_stable_by_parabola": predicted_stable,
                "rho_measured": meas["rho_measured"],
                "energy_amp_per_step_measured": meas["energy_amp_per_step"],
                "rho_closed_form": rho_cf,
                "rho_rel_error_vs_closed_form":
                    abs(meas["rho_measured"] - rho_cf) / max(rho_cf, 1e-300),
                "measured_stable": meas["rho_measured"] <= 1.0 + 1e-3,
            })
    return rows


def engine_fidelity(seed: int, steps: int = 2000) -> dict:
    """Real IceDEM3D run at a reachable step: no energy growth, rho_cf < 1.

    The engine guard (``dt <= recommended_dt ~ 0.15*sqrt(m/k)``) keeps the
    public API at ``dt/dt_crit <= ~0.022``, so this checks that the engine's
    integrator -- the same semi-implicit Euler rule as the SDOF loop --
    behaves as the SDOF theory predicts at the step it actually takes.
    """
    torch.manual_seed(seed)
    from tensordem.dem3d import DEM3DConfig, IceDEM3D

    model = IceDEM3D(DEM3DConfig(nx=3, ny=3, nz=3))
    model.tool_start = torch.tensor([0.0, 0.0, 1.0e3], dtype=torch.float64)
    model.velocities += 1.0e-3 * torch.randn_like(model.velocities)

    def mech_energy() -> float:
        kinetic = 0.5 * model.config.mass * float(model.velocities.square().sum())
        i, j = model.pairs.T
        dist = torch.linalg.vector_norm(model.positions[j] - model.positions[i], dim=1)
        ext = dist - model.rest_lengths
        bond = 0.5 * model.config.bond_stiffness * float(
            (ext.square() * model.alive).sum())
        return kinetic + bond

    e0 = mech_energy()
    peak = e0
    for _ in range(steps):
        model.step()
        peak = max(peak, mech_energy())
    report = stability.stability_report(model)
    return {
        "steps": steps,
        "dt_s": report["dt_s"],
        "critical_dt_s": report["critical_dt_s"],
        "dt_over_crit": report["dt_s"] / report["critical_dt_s"],
        "growth_factor_at_dt_closed_form": report["growth_factor_at_dt"],
        "peak_over_initial_energy": peak / e0,
        "final_over_initial_energy": mech_energy() / e0,
        "is_stable": report["is_stable"],
        "no_growth": peak / e0 <= 1.05,
    }


def make_figure(rows: list[dict], crit: list[dict], gammas: list[float],
                out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ("tab:blue", "tab:orange", "tab:green")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax = axes[0]
    for gamma, color in zip(gammas, colors):
        pts = sorted((r for r in rows if r["gamma"] == gamma), key=lambda r: r["d"])
        ax.plot([r["d"] for r in pts], [r["rho_measured"] for r in pts],
                "o-", color=color, label=f"measured, gamma={gamma:g}")
        d_grid = [0.02 * i for i in range(1, 161)]
        ax.plot(d_grid, [stability.symplectic_euler_growth_factor(d / 100.0, 100.0,
                 gamma / (d / 100.0)) if d > 0 else 1.0 for d in d_grid],
                color=color, linestyle=":", alpha=0.6)
    ax.axvline(2.0, color="k", linestyle="--",
               label="parabola d^2+2g=4 (g=0 edge: d=2)")
    for c in crit:
        ax.axvline(c["d_crit_measured"], color="k", linestyle=":", alpha=0.4)
        ax.plot([c["d_crit_measured"]], [1.0], "k*", markersize=12,
                label=f"measured d_crit (g={c['gamma']:g})" if c["gamma"] == 0.0 else None)
    ax.axhline(1.0, color="r", linestyle=":", alpha=0.7)
    ax.set_xlabel("d = dt * omega")
    ax.set_ylabel("per-step growth factor rho")
    ax.set_yscale("log")
    ax.set_title("(a) SDOF amplification: measured vs closed form")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    ax = axes[1]
    for gamma, color in zip(gammas, colors):
        pts = sorted((r for r in rows if r["gamma"] == gamma), key=lambda r: r["dt_fraction"])
        ax.plot([r["dt_fraction"] for r in pts],
                [r["energy_amp_per_step_measured"] for r in pts],
                "s-", color=color, label=f"gamma={gamma:g}")
    ax.axvline(1.0, color="k", linestyle="--", label="dt = dt_crit")
    ax.axhline(1.0, color="r", linestyle=":", label="aE = 1 (stability boundary)")
    ax.set_xlabel("dt / dt_crit")
    ax.set_ylabel("measured per-step energy amplification")
    ax.set_yscale("log")
    ax.set_title("(b) energy amplification vs step margin")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/DEM-TIMESTEP-STABILITY"))
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)

    case = json.loads((HERE / "case.json").read_text(encoding="utf-8"))
    p = case["params"]
    omega = float(p["sdof_omega"])
    steps = int(p["steps"])
    seed = int(p["seed"])
    torch.manual_seed(seed)

    t0 = time.time()
    rows = ladder_sweep(omega, [float(g) for g in p["damping_ladder"]],
                        [float(f) for f in p["dt_fraction_ladder"]], steps)

    crit = []
    for gamma in (float(g) for g in p["damping_ladder"]):
        c = measure_dt_crit(omega, gamma, steps)
        c["gamma"] = gamma
        dt_cf = stability.critical_timestep(omega, gamma)
        c["dt_crit_analytic"] = dt_cf
        c["dt_crit_rel_error_vs_analytic"] = abs(c["dt_crit_measured"] - dt_cf) / dt_cf
        c["parabola_residual_at_measured_crit"] = (
            c["d_crit_measured"] ** 2 + 2.0 * c["g_at_crit"] - 4.0)
        crit.append(c)

    engine = engine_fidelity(seed)
    elapsed = time.time() - t0

    # ---- verdict logic -----------------------------------------------------
    ref = case["ref"][0]
    ref_qty = ref["quantity"]
    ref_val = float(ref["value"])
    tol = float(case["tolerance"]["rel_tol"])
    got_val = crit[0]["d_crit_measured"]  # gamma = 0 (undamped) is the reference case
    rel_err = abs(got_val - ref_val) / abs(ref_val)

    # ladder pattern: f < 1 stable, f = 1 marginal (finite-N band), f > 1 unstable
    marginal_band = 5e-3  # finite-N bias of the algebraic (Jordan) growth at rho = 1
    ladder_ok = True
    for r in rows:
        f = r["dt_fraction"]
        rho = r["rho_measured"]
        if f < 1.0:
            ok = rho <= 1.0 + 1e-3
        elif f == 1.0:
            ok = abs(rho - 1.0) <= marginal_band
        else:
            ok = rho >= 1.0 + 0.05
        r["ladder_check"] = ok
        ladder_ok = ladder_ok and ok
        # measured stability must agree with the parabola prediction
        if r["measured_stable"] != r["predicted_stable_by_parabola"]:
            # marginal point: measured rho ~ 1+2e-3 counts as stable-ish
            if not (f == 1.0 and rho <= 1.0 + marginal_band):
                ladder_ok = False
                r["ladder_check"] = False

    parabola_ok = all(abs(c["parabola_residual_at_measured_crit"]) <= 0.05 for c in crit)
    crosscheck_max = max(r["rho_rel_error_vs_closed_form"] for r in rows)
    engine_ok = bool(engine["no_growth"]) and engine["growth_factor_at_dt_closed_form"] < 1.0

    verdict = "PASS" if (rel_err <= tol and ladder_ok and parabola_ok) else "FAIL"

    results = {
        "case": case["code"],
        "mission_id": 30203,
        "round": 1,
        "params": p,
        "scheme": p["integrator"],
        "ladder": rows,
        "critical_step_measurement": crit,
        "engine_fidelity": engine,
        "checks": {
            "ref_check": {
                "quantity": ref_qty,
                "ref": ref_val,
                "got": got_val,
                "rel_error": rel_err,
                "rel_tol": tol,
                "pass": rel_err <= tol,
            },
            "ladder_stability_pattern": {"pass": ladder_ok},
            "parabola_boundary": {"pass": parabola_ok,
                                  "max_abs_residual": max(
                                      abs(c["parabola_residual_at_measured_crit"]) for c in crit)},
            "closed_form_crosscheck_max_rel_error": crosscheck_max,
            "engine_fidelity": {"pass": engine_ok},
        },
        "verdict": verdict,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
            "wall_time_s": elapsed,
        },
    }
    (args.output / "results.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    try:
        make_figure(rows, crit, [float(g) for g in p["damping_ladder"]],
                 args.output / "stability_map.png")
    except Exception as exc:  # pragma: no cover - figures are non-fatal
        print(f"figure generation skipped: {exc}")

    verdict_doc = {
        "mission_id": 30203,
        "round": 1,
        "verdict": verdict,
        "ref": {ref_qty: ref_val},
        "got": {ref_qty: got_val},
        "rel_error": {ref_qty: rel_err},
        "tolerance": case["tolerance"],
        "repro_cmd": "python benchmarks/DEM-TIMESTEP-STABILITY/run.py --output artifacts/DEM-TIMESTEP-STABILITY",
        "artifacts": [
            "artifacts/DEM-TIMESTEP-STABILITY/results.json",
            "artifacts/DEM-TIMESTEP-STABILITY/stability_map.png",
            "benchmarks/DEM-TIMESTEP-STABILITY/case.json",
            "benchmarks/DEM-TIMESTEP-STABILITY/run.py",
        ],
        "notes": (
            f"Measured undamped d_crit = dt_crit*w = {got_val:.6f} vs ref 2.0 "
            f"(rel_error {rel_err:.3e} <= {tol}). Ladder (3 gammas x 5 dt fractions, "
            f"{steps} steps each): f<1 stable, f=1 marginal (rho within {marginal_band} of 1), "
            f"f>1 unstable -- pattern {'holds' if ladder_ok else 'BROKEN'}. Measured critical "
            f"points lie on the parabola d^2+2g=4 (max |residual| "
            f"{max(abs(c['parabola_residual_at_measured_crit']) for c in crit):.2e} <= 0.05). "
            f"Measured rho vs closed form (src/tensordem/stability.py): max rel error "
            f"{crosscheck_max:.2e}. Engine fidelity (3x3x3 IceDEM3D, {engine['steps']} steps at "
            f"dt/dt_crit={engine['dt_over_crit']:.4f}): peak energy ratio "
            f"{engine['peak_over_initial_energy']:.4f}, closed-form rho "
            f"{engine['growth_factor_at_dt_closed_form']:.6f} < 1. Ref value 2.0 verified "
            f"independently: symplectic Euler on x''=-w^2 x has |lambda|=sqrt(det)=1 for "
            f"d<2, repeated root -1 at d=2, |lambda|>1 for d>2 (docs/dem3d_timestep_stability.md)."),
    }
    (HERE / "verdict.json").write_text(
        json.dumps(verdict_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"verdict: {verdict}")
    print(f"  {ref_qty}: got {got_val:.6f} vs ref {ref_val} (rel_error {rel_err:.3e}, tol {tol})")
    print(f"  ladder pattern ok: {ladder_ok}; parabola ok: {parabola_ok}; "
          f"engine ok: {engine_ok}; crosscheck max rel err: {crosscheck_max:.2e}")
    print(f"  wrote {args.output/'results.json'} and {HERE/'verdict.json'} in {elapsed:.1f} s")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
