# ADNUM C15 — event-aware sensitivity of a tensile bonded-particle pair

Parent [TensorPlatform #1405](https://github.com/cxs503/TensorPlatform/issues/1405). Base TensorDEM main acd9064375c337384e445b09dcef4e8ea2819094. No model training.

## Formulation and scope

IceDEM and diff.Rollout use a linear tensile spring, irreversible threshold decision at step start, and post-break contact. Existing fixed-event AD treats the boolean survival schedule as constant and excludes the failure-strain parameters. That is a valid within-schedule derivative of the sampled solver, not the sensitivity of continuously moving event times. This independent opt-in tensile pair reference preserves the linear spring law, strict threshold and released spring energy; it does not alter either production path. No shear, contact after tensile separation, damping, external tool or interacting network. Two bodies reduced to their relative coordinate with reduced mass m, initial extension zero and separating speed v>0; rest length L, stiffness k, threshold extension s=L*eps. Time horizon T before the first unbroken return to zero extension. Before break x(t)=v*sin(w*t)/w, w=sqrt(k/m). If s is strictly below the maximum extension over the horizon, locate first ascending crossing tau=asin(w*s/v)/w. After break free flight x(T)=x(tau)+v(tau)*(T-tau), v(T)=v(tau), release E=k*x(tau)^2/2. Otherwise harmonic motion, no release and a separate event mask false (time sentinel T). Equality at grazing or horizon is not a strict crossing.

Analytic derivative from the event equation: d tau / d eps = L / v(tau); v(tau)=sqrt(v^2-k*s^2/m), d v(tau)/d eps = -k*s*L/(m*v(tau)). AD differentiates the exact event flow with jacrev/vmap. FD compares the same flow at relative parameter perturbations, rejecting changed event status; no classical derivative claimed at onset/grazing. Deliberate frozen-time AD negative control fixes tau while evaluating the identical unperturbed response, losing the event-time correction. The separate sampled semi-implicit Euler reference detects strict threshold at step start, showing its quantized schedule; this is not the full IceDEM integrator. Energy ledger includes kinetic energy, surviving spring energy and released spring energy.

## Reproduction

```sh
python -m pip install -e '.[test,torch]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH=src:. python -m pytest -q tests/test_bond_event_sensitivity.py
PYTHONPATH=src:. python -m examples.adnum_c15
PYTHONPATH=src:. python -m examples.adnum_c15_diagnostics
```

Standalone local package containing exact new code only, not a full repository checkout or production integration test. Python 3.13.5, torch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0, x86_64, FP64 single thread. Four new files' Git blob hashes match local executed files. 10 targeted tests pass. Compact JSON retains every timing sample and negative diagnostics; full input/output arrays, ODE and finite-difference references in local reproduction archive. Original evidence SHA256 087e4c2a323bd383d39915524cfca90ee689e462618f9a1c6780447a276ae8b3; diagnostic SHA256 1bd31f04fada9b9214b2eacd84561113a3d7dd84ad6e2bbf33e131d965b08630.

## Matched measurements

Three sizes 32/256/4096 independent pairs, half break and half remain intact, seed42, k between 6 and 10, v .6..1, m=.5,L=1,T=.45. One warmup plus seven measurements per combination, 84 calls including 21 intentionally unqualified frozen-time calls. For all three valid backends and all sizes, per-parameter column error <1e-7. Max AD/analytic relative column error 1.801e-16, FD 4.732e-11. Full mixed-unit matrix norms are only numerical comparisons in the declared units, not dimensionless physical validation; column checks also reported. Frozen-time full matrix error .924-.925; its threshold column misses 100% of the reference derivative. Exact energy ledger relative error <=6.162e-16. 12 independently integrated DOP853 event/terminal states (rtol1e-12, atol1e-14, max step .01) agree with exact response to max absolute 2.221e-16; 6 additional independent ODE centered-FD Jacobian comparisons agree with event-aware AD to <=6.830e-11. No new claim about full DEM rollout.

|Pairs|Analytic ms|FD ms|Event AD ms|Frozen AD ms (FAIL)|
|---:|---:|---:|---:|---:|
|32|.245847|.381806|1.585781|1.414440|
|256|.340500|.497515|1.958543|1.775989|
|4096|1.352491|2.570161|3.509868|3.047466|

At 4096, event-aware AD costs 2.60x analytic and 1.37x FD. Frozen AD is not an accuracy-qualified competitor. Full local 4x3 Jacobian, not a scalar objective reverse-gradient timing. Six independent RSS probes, one measurement/configuration, three small warmups. At 32768 pairs AD high-water increment 23.63 MiB (absolute peak 363.65 MiB), analytic/FD increment zero (high-water reuse, not zero memory), absolute peaks 339.52 MiB. Output 3 MiB. No full trajectory or GPU memory claim.

## Event-time negative controls

Example k=8, eps=.08, v=.8: tau=.1028792115, v(T)=.7332121112, x(T)=.3345131662, released energy=.0256. Sensitivity to eps: dx=-.605983729, dv=-1.745743122, dE=.64, dtau=1.363861814, versus zero in every frozen-time derivative. These are measured exact-model derivatives. A 1e-7 perturbation of the threshold at 64 sampled steps changes none of the response components (same discrete schedule). Sampled event-time absolute error decreases from .009620788 at 16 steps to .000392273 at 1024 steps; quantization creates plateaus and nonmonotonic state error, so do not infer a smooth convergence order. Sampled release error .004797171 -> .000184370. Six FD step sweep rows show the tradeoff between truncation and cancellation.

Approach grazing threshold eps=.2 from below; relative gap 1e-2/1e-4/1e-6/1e-8 yields d tau / d eps 8.8610/88.3906/883.8837/8838.8348. AD agrees on each transversal branch, but the derivative diverges at grazing; fail closed there and for FD crossing the event branch. No smoothing or surrogate gradient introduced.

## Remaining work

Full IceDEM integration, event localization in the time-discrete many-body scheme, simultaneous/competing tensile and shear failures, recontact, fracture network topology changes, experimentally validated fracture criteria, GPU/SDAA and full CI remain open. This is a first event-aware numerical reference, not general fracture sensitivity or engineering validation.
