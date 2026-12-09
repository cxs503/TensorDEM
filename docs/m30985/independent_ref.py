#!/usr/bin/env python3
"""Independent recomputation of the Hertz closed-form reference (m30985 audit).

Deliberately does NOT import run.py or tensordem: computes everything from
first principles using only the physical constants in case.json.

Sources:
  - Johnson, K.L. (1985) "Contact Mechanics", Cambridge UP, Ch. 3 & 13:
    undamped Hertz sphere-plane impact, contact duration
    T_c = 2.87 (m^2 / (E*^2 R* v))^(1/5)   (2.87 is the rounded exact constant)
  - Exact constant derived here from energy conservation:
    T_c = 2.94336 * (15/16)^(2/5) * (m^2/(E*^2 R* v))^(1/5)
    where 2.94336 = 2 * (2/5) * Gamma(2/5) * Gamma(1/2) / Gamma(9/10)
  - Landau & Lifshitz, Theory of Elasticity (Hertz contact).
"""
import json
import math

with open("/root/tp-agent/work/m30985/benchmarks/DEM-HERTZ-CONTACT-DURATION/case.json") as f:
    case = json.load(f)
p = case["params"]

R = p["radius"]            # 0.01 m
rho = p["density"]         # 7800 kg/m^3
E = p["young_modulus"]     # 2e11 Pa
nu = p["poisson_ratio"]    # 0.3
v = p["impact_velocity"]   # 1 m/s

# sphere mass
m = (4.0 / 3.0) * math.pi * R ** 3 * rho
# effective modulus vs rigid plane: 1/E* = (1-nu^2)/E + 0
e_star = E / (1.0 - nu ** 2)
# effective radius vs rigid plane: 1/R* = 1/R + 0
r_eff = R

# closed form with the rounded constant 2.87 (as in case.json ref)
tc_287 = 2.87 * (m ** 2 / (e_star ** 2 * r_eff * v)) ** 0.2

# exact constant from the beta-function integral (independent derivation)
c_exact = 2.0 * (2.0 / 5.0) * math.gamma(2.0 / 5.0) * math.gamma(0.5) / math.gamma(9.0 / 10.0)
tc_exact = c_exact * (m ** 2 / (e_star ** 2 * r_eff * v)) ** 0.2

# max overlap: energy conservation (1/2) m v^2 = (8/15) E* sqrt(R*) delta^2.5
delta_max = (15.0 * m * v ** 2 / (16.0 * e_star * math.sqrt(r_eff))) ** 0.4

ref_case = case["ref"][0]["value"]
print(json.dumps({
    "m_kg": m,
    "e_star_pa": e_star,
    "r_eff_m": r_eff,
    "tc_const_287_s": tc_287,
    "tc_exact_const": c_exact,
    "tc_exact_s": tc_exact,
    "delta_max_m": delta_max,
    "case_ref_s": ref_case,
    "ref_vs_tc_287_rel": abs(ref_case - tc_287) / tc_287,
    "ref_vs_tc_exact_rel": abs(ref_case - tc_exact) / tc_exact,
}, indent=2))
