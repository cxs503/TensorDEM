# ADNUM C14 — frictionless Hertz pair response and implicit midpoint

Parent: [TensorPlatform #1405](https://github.com/cxs503/TensorPlatform/issues/1405). Base TensorDEM commit d4fa90340b5f466dcf24fca42c8c4c6913cb6369. Classical numerical integration; no neural network training.

## Matched mathematical formulation

Reuse dem3d.hertz_normal_force and dem3d.hertz_contact_potential. For q=x1-x2, r=|q|, n=q/r, delta=max(Rsum-r,0), U=(8/15)E*sqrt(R*) delta^(5/2), F=-grad(U)=Fn n. The analytic force Jacobian is -kn n⊗n+(Fn/r)(I-n⊗n), kn=2E*sqrt(R*delta). AD computes the same energy gradient and its Jacobian by local batched grad_and_value/jacrev. Both force and Jacobian vanish at touching and in separation, without smoothing. Coincident centers are rejected. Geometric rotation of the normal is included. No AD is needed for the analytic backend.

The relative two-body ODE is q''=F/mred. Implicit midpoint solves R(x)=x-q-dt*v-dt²/(2mred) F((q+x)/2)=0 with exact Jacobian I-dt²/(4mred) dF/dq. Both backends use identical Newton iteration, backtracking and tolerance (1e-12 m). A failed solve raises, preserving inputs. The module is an opt-in reusable independent-pair integrator, not a replacement of DEM3D explicit stepping or a coupled contact-network solve. Explicit velocity Verlet is an additional non-AD method reference, not the matched derivative baseline.

## Reproduction and evidence provenance

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_hertz_pair_implicit.py
python examples/adnum_c14.py --device cpu --output c14_evidence.json
python examples/adnum_c14_memory.py
# Later GPU kernel benchmark:
python examples/adnum_c14.py --device cuda --skip-impact --output c14_gpu.json
```

Measured locally with Python 3.13.5, PyTorch 2.10.0+cpu, Intel Xeon Platinum 8573C, x86_64, FP64, one thread. Full repo clone was unavailable (DNS); isolated replay used exact selected Hertz helper functions from the fixed base and the new module. Nine targeted tests passed, including analytic/AD consistency, contact/separation/first touch, directional central difference, oblique batched independence, angular momentum, free flight, disabled-AD analytic path and fail-closed Newton. Exact source/test/benchmark blob hashes checked against the branch. The full original evidence JSON (including each representative trajectory) is supplied in the CPU reproducibility archive; its SHA256 is 24aeed82ca8a2283cfcb9c0ebdacd6cae2b13fb3e216b6af6edcccfda687ea91. The repository [compact record](adnum_c14_cpu_summary.json) preserves every measured timing sample and numerical summary without the time histories. [Memory records](adnum_c14_memory.json) are separate. No full-package CI or independent external reproduction is claimed.

## Local pair response

One warmup and seven measured calls per configuration, 42 timings. Same deterministic states, mixed contact/noncontact, same FP64 outputs (potential, force, 3x3 force Jacobian).

| Pairs | Analytic median ms | AD median ms | AD/analytic |
|---:|---:|---:|---:|
|32|0.1000|1.6585|16.59|
|256|0.2005|1.8696|9.33|
|4096|0.9557|3.4867|3.65|

Maximum relative force difference 1.264e-16, maximum relative Jacobian difference 1.627e-16. Energy identical. Timing samples include a 13.44 ms analytic outlier at 4096; no removal. This is local response cost, not a whole DEM step or the scalar-gradient 3x gate.

## Head-on elastic collision

Rsum=0.1 m, R*=0.025 m, E*=1e6 Pa, reduced mass=0.05 kg, incoming relative speed=0.5 m/s. Independent energy/quadrature reference: K=(4/3) E*sqrt(R*), delta_max=(5mred v0²/(4K))^0.4=0.001405932641427618 m; contact duration tc=(0.8 delta_max/v0)Beta(0.4,0.5)=0.008276093308691983 s, restitution=1, total energy=0.00625 J. Integrate until approximately 1.2tc; detect separation by linear interpolation. One warmup and five timed trajectories each, 45 timed runs. Three dt levels: tc/20, tc/40, tc/80. All runs passed original benchmark assertions; thresholds 3% duration, overlap and restitution error, 5% maximum energy deviation. Observed errors are far smaller.

| Steps per tc | Verlet median ms | Analytic midpoint ms | AD midpoint ms | Midpoint Newton corrections |
|---:|---:|---:|---:|---:|
|20|2.2588|16.6560|174.7743|38|
|40|3.6081|34.5152|321.9724|66|
|80|7.9204|43.7875|445.8884|80|

| Steps per tc | Method | Duration error % | Maximum overlap error % | Maximum energy deviation % |
|---:|---|---:|---:|---:|
|20|Verlet|0.134195|0.134523|0.337253|
|20|Either midpoint|0.258517|0.097793|0.246917|
|40|Verlet|0.032938|0.031976|0.082587|
|40|Either midpoint|0.064419|0.025701|0.064404|
|80|Verlet|0.008149|0.007714|0.021319|
|80|Either midpoint|0.016062|0.006619|0.016557|

Analytic/AD midpoint recorded trajectories identical at all three levels (maximum absolute difference over saved fields 0); restitution at tc/80 is 1.0000003684923. Duration error decreases approximately quadratically when dt halves. Midpoint improves maximum energy deviation and sampled peak overlap error in this test, but Verlet has lower duration error and much lower runtime. No unconditional nonlinear stability or increased usable dt has been demonstrated. AD is 9.33–10.49x slower than analytic midpoint for a single pair. Both midpoint backends evaluate the tangent in backtracking trials; avoiding unnecessary tangent evaluations is a candidate optimization.

## CPU memory

Linux ru_maxrss; one independent process per configuration, three 32-pair warmups, then one target call. High-water increment includes allocator behavior, not exact steady-state working memory.

| Pairs | Analytic increment MiB | AD increment MiB | Analytic total peak MiB | AD total peak MiB |
|---:|---:|---:|---:|---:|
|4096|1.75|0.625|255.20|312.70|
|32768|11.79|15.41|266.19|328.08|

Output size is 104 bytes/pair for FP64 energy, force and Jacobian. The AD runtime has higher total RSS at both scales. One memory sample per configuration; repeat independently before performance claims.

## Limits and follow-up

This is an independent, conservative frictionless pair, small overlap, fixed effective material parameters, no friction, damping, bond failure, many-body assembly, or full DEM3D integration. The C14 scientific evidence is numerical/analytic, not experimental ice-contact validation. No GPU figures, production suite pass, or paper-readiness claim. Keep CPU work moving; final GPU timing/memory and multi-contact implicit solve, broader time-step/energy tests, independent full-checkout regressions and performance optimization remain open. C15 breakage/event sensitivity is separate.
