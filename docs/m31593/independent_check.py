#!/usr/bin/env python3
"""m31593 independent re-verification of BENCH-DEM-INTEGRATOR-CONVERGENCE-ORDER.

Deliberately independent of the shipped benchmark code:
  * pure-Python symplectic Euler (no repo code, no numpy, no torch)
  * own log-log least-squares fit
  * own analytic exact solution
  * direct comparison of the shipped engine step vs the explicit scheme

Checks:
  A. T = 0.25 s (shipped config): 4-point ladder, fit p, gates.
  B. T = pi s (original spec, 5 periods): verify the superconvergence
     claim (p ~ 3) that justifies the documented deviation.
  C. Shipped engine (tensordem.dem3d.IceDEM3D) step == explicit scheme.
  D. rel_error of fitted p vs ref p = 1.0.
"""
import json
import math
import sys

sys.path.insert(0, "src")

M = 1.0          # kg
K = 100.0       # N/m
W = math.sqrt(K / M)   # 10 rad/s
A = 0.1         # m
V0 = 0.0        # m/s


def exact(t):
    return A * math.cos(W * t) + V0 * math.sin(W * t) / W


def symplectic_euler(dt, T):
    """v_{n+1} = v_n + dt*F(x_n)/m ; x_{n+1} = x_n + dt*v_{n+1}."""
    x, v = A, V0
    n = int(round(T / dt))
    for _ in range(n):
        v = v + dt * (-K * x) / M
        x = x + dt * v
    return x


def fit_p(dts, errs):
    """log-log least-squares slope (own implementation)."""
    xs = [math.log(d) for d in dts]
    ys = [math.log(e) for e in errs]
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / sxx


def ladder(T):
    dts = [T / 100.0, T / 200.0, T / 400.0, T / 800.0]
    errs = [abs(symplectic_euler(dt, T) - exact(T)) for dt in dts]
    return dts, errs


out = {}

# --- A. shipped config T = 0.25 s -----------------------------------------
dts, errs = ladder(0.25)
p = fit_p(dts, errs)
out["A_T0.25"] = {
    "dt": dts,
    "errors": errs,
    "p_fit": p,
    "x_exact_T": exact(0.25),
    "monotone_decreasing": all(e2 < e1 for e1, e2 in zip(errs, errs[1:])),
    "finest_below_1e-3": errs[-1] < 1e-3,
    "p_in_0.85_1.15": 0.85 <= p <= 1.15,
    "rel_error_vs_ref1.0": abs(p - 1.0) / 1.0,
}

# --- B. original spec T = pi (5 periods) ----------------------------------
dts_b, errs_b = ladder(math.pi)
p_b = fit_p(dts_b, errs_b)
out["B_T_pi_original_spec"] = {
    "dt": dts_b,
    "errors": errs_b,
    "p_fit": p_b,
    "note": "if p ~ 3 here, the original spec's primary gate is unsatisfiable "
            "by a correct first-order integrator (degenerate measurement point)",
}

# --- C. shipped engine vs explicit scheme ---------------------------------
from tensordem.integrator_order import build_3d_engine, run_engine_oscillator  # noqa: E402

dt_c = 0.0025
T_c = 0.25
n_c = int(round(T_c / dt_c))
xs_engine = run_engine_oscillator(build_3d_engine(dt_c, mass=M, amplitude=A), n_c, stiffness=K)
xs_ref = []
x, v = A, V0
for _ in range(n_c):
    v = v + dt_c * (-K * x) / M
    x = x + dt_c * v
    xs_ref.append(x)
max_diff = max(abs(a - b) for a, b in zip(xs_engine, xs_ref))
out["C_engine_vs_scheme"] = {
    "dt": dt_c,
    "max_abs_diff_m": max_diff,
    "engine_equals_scheme": max_diff == 0.0,
}

print(json.dumps(out, indent=2))
with open("docs/m31593/independent_check.json", "w") as fh:
    json.dump(out, fh, indent=2)
