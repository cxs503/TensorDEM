"""Gradient checks of the differentiable rollout, :mod:`tensordem.diff`.

What is pinned here, in order:

* the rollout *is* the forward solver: same forces at every step of a
  trajectory in which five bonds break, same trajectory, also for a tool
  radius other than the default;
* the gradient of the tool work with respect to the contact parameters is the
  central finite difference -- in a rollout without failure and in one with
  failures.  Autograd differentiates under a fixed schedule of discrete events
  (bond failures, tool contact), so the difference is only taken on batch
  members whose schedule is the one autograd saw, and that is asserted;
* the activation checkpoint changes neither the objective nor its gradient and
  cuts the tensors kept for the backward pass;
* a batch of parameter vectors gives the trajectories of its members and costs
  less than rolling them out one by one;
* a load on a frozen particle has an exactly zero gradient (trap 1), a load on
  a free particle near the tool does not;
* the gradient is usable: two contact parameters are recovered from a
  synthetic tool-force record by Gauss-Newton steps on an autodiff Jacobian.
"""
from __future__ import annotations

import pytest
import torch
from gradcheck_kit import (
    FD_STEPS,
    autograd_of,
    central_fd,
    central_fd_batched,
    check_gradient,
    format_sweep,
    perturbation_stack,
    rel_error,
)
from tensordem.dem import DEMConfig, IceDEM
from tensordem.diff import PARAMETER_ORDER, DiffParams, Rollout

# Acceptance of the differentiable-rollout item: autograd against a central
# difference.  The measured errors are far below it.
TOL = 1e-4
SWEEP = (1e-3, 1e-4, 1e-5, 1e-6, 1e-7)
STEPS_WITHOUT_FAILURE = 200      # the tool meets the ice at step 146
STEPS_WITH_FAILURE = 400         # five bonds break around step 333


def batch(rollout: Rollout, values: torch.Tensor, steps: int, **kwargs):
    """``rollout_batch`` with the solver's failure strains and checkpointing on."""
    config = rollout.config
    kwargs.setdefault("checkpoint", True)
    return rollout.rollout_batch(values, steps, breaking_strain=config.breaking_strain,
                                 shear_breaking_strain=config.shear_breaking_strain, **kwargs)


def single(rollout: Rollout, values: torch.Tensor, steps: int, **kwargs):
    config = rollout.config
    return rollout.rollout(DiffParams(values, config.breaking_strain,
                                      config.shear_breaking_strain), steps, **kwargs)


def schedule(run) -> torch.Tensor:
    """Discrete events of every step: bond state and whether the tool touches."""
    return torch.cat((run.alive, (run.reaction.abs().sum(dim=-1) > 0)[..., None]), dim=-1)


def rolled_out_with_one_schedule(rollout, stack, steps):
    """Roll the ``2n`` perturbed members and assert they share one schedule."""
    with torch.no_grad():
        run = batch(rollout, stack, steps)
        events = schedule(run)
    assert bool((events == events[0]).all()), (
        "the perturbed members do not break bonds or touch the tool in the "
        "same steps: the finite difference is taken on another branch than "
        "the autograd gradient")
    return run


@pytest.fixture(scope="module")
def rollout():
    torch.manual_seed(0)
    return Rollout(IceDEM(DEMConfig()))


@pytest.fixture(scope="module")
def forward():
    """Forward solver run, with its forces recorded every 25 steps."""
    model = IceDEM(DEMConfig())
    states, forces = [], []
    for step in range(STEPS_WITH_FAILURE):
        state = (model.positions.clone(), model.velocities.clone(),
                 model.alive.clone(), model.time)
        if step % 25 == 0:
            force, reaction = model.forces()
            forces.append((state, force, reaction, model.alive.clone()))
        states.append(state)
        model.step()
    states.append((model.positions.clone(), model.velocities.clone(),
                   model.alive.clone(), model.time))
    assert model.broken_bonds == 5
    return model, states, forces


# -- the batched difference of the kit ---------------------------------------
def test_batched_difference_is_the_looped_difference():
    def objective(x):
        return (torch.sin(x) * x.square()).sum(dim=-1)

    x = torch.tensor([0.3, -1.2, 2.5], dtype=torch.float64)
    for step in FD_STEPS:
        looped = central_fd(objective, x, step)
        batched = central_fd_batched(objective, x, step)
        assert float((batched - looped).abs().max()) <= 1e-15 * float(looped.abs().max())


def test_perturbation_is_relative_to_each_component():
    x = torch.tensor([2000.0, 0.1, 0.0], dtype=torch.float64)
    stack, steps = perturbation_stack(x, 1e-3)
    assert stack.shape == (6, 3)
    assert steps.tolist() == pytest.approx([2.0, 1e-4, 2.0])
    k = torch.arange(3)
    assert (stack[2 * k, k] - x).tolist() == pytest.approx(steps.tolist(), rel=1e-12)
    assert (stack[2 * k + 1, k] - x).tolist() == pytest.approx((-steps).tolist(), rel=1e-12)
    others = stack.clone()
    others[2 * k, k], others[2 * k + 1, k] = x, x
    assert torch.equal(others, x.expand(6, -1))


def test_batched_difference_rejects_a_wrong_shape():
    with pytest.raises(AssertionError, match="one scalar per member"):
        central_fd_batched(lambda stack: stack.sum() * torch.ones(1),
                           torch.ones(2, dtype=torch.float64), 1e-3)


# -- the rollout is the forward solver ---------------------------------------
def test_forces_are_the_forward_solver_forces_along_the_trajectory(rollout, forward):
    config = rollout.config
    params = DiffParams.from_config(config)
    batched = DiffParams(params.values[None], params.breaking_strain, params.shear_breaking_strain)
    checked = 0
    for (positions, velocities, alive, time), force, reaction, alive_after in forward[2]:
        mine, my_reaction, my_alive = rollout.forces(
            positions[None], velocities[None], alive[None], batched, time)
        assert float((mine[0] - force).abs().max()) <= 1e-12 * float(force.abs().max())
        scale = float(reaction.abs().max())
        assert float((my_reaction[0] - reaction).abs().max()) <= 1e-12 * max(scale, 1.0)
        assert bool((my_alive[0] == alive_after).all())
        checked += 1
    assert checked == 16


def test_trajectory_is_the_forward_solver_trajectory(rollout, forward):
    model, states = forward[0], forward[1]
    run = single(rollout, DiffParams.from_config(rollout.config).values, len(states) - 1)
    for name, a, b in (
            ("positions", run.positions, torch.stack([s[0] for s in states])),
            ("velocities", run.velocities, torch.stack([s[1] for s in states]))):
        error = float((a - b).abs().max())
        assert error <= 1e-12 * float(b.abs().max()), f"{name}: max diff {error:.3e}"
    assert bool((run.alive == torch.stack([s[2] for s in states[1:]])).all())
    assert run.broken[-1].item() == model.broken_bonds == 5
    assert run.tool_work().item() == pytest.approx(model.accounting["tool_work_J"], rel=1e-12)


def test_trajectory_matches_the_solver_for_another_tool_radius(rollout):
    config = DEMConfig(tool_radius=0.12)
    model = IceDEM(config)
    values = DiffParams.from_config(config).values
    run = single(rollout, values, STEPS_WITH_FAILURE)
    worst = 0.0
    for step in range(STEPS_WITH_FAILURE):
        model.step()
        worst = max(worst, float((run.positions[step + 1] - model.positions).abs().max()))
    assert worst <= 1e-12 * float(model.positions.abs().max())
    assert run.broken[-1].item() == model.broken_bonds


# -- gradients --------------------------------------------------------------
def test_tool_work_gradient_without_failure(rollout):
    steps = STEPS_WITHOUT_FAILURE
    values = DiffParams.from_config(rollout.config).values

    def work(v):
        return batch(rollout, v[None], steps).tool_work()[0]

    def work_batch(stack):
        return batch(rollout, stack, steps).tool_work()

    # Within 200 steps only the particle on the tool axis is touched, and the
    # tool keeps its clearance: that overlap does not contain the tool radius.
    zero = torch.zeros(len(PARAMETER_ORDER), dtype=torch.bool)
    zero[PARAMETER_ORDER.index("tool_radius")] = True
    sweep = check_gradient(work, values, tol=TOL, steps=SWEEP, name="dJ/dp, 200 steps",
                           fn_batch=work_batch, zero=zero)
    best = min(sweep, key=sweep.get)
    stack, _ = perturbation_stack(values, best)
    run = rolled_out_with_one_schedule(rollout, stack, steps)
    assert int(run.broken.max()) == 0
    assert bool((run.reaction.abs().sum(dim=-1) > 0).any())
    # every live component against its own magnitude, at the best step
    ad = autograd_of(work, values)
    fd = central_fd_batched(work_batch, values, best)
    print(f"\n200 steps, best step {best:.0e}: {format_sweep(sweep)}")
    for index, name in enumerate(PARAMETER_ORDER):
        error = rel_error(ad[index:index + 1], fd[index:index + 1])
        print(f"  dJ/d{name:<17s} ad {float(ad[index]):+.6e}  fd {float(fd[index]):+.6e}  "
              f"{'zero by construction' if zero[index] else f'rel {error:.1e}'}")
        if not zero[index]:
            assert error < TOL, name


def test_tool_work_gradient_through_bond_failures(rollout):
    steps = STEPS_WITH_FAILURE
    values = DiffParams.from_config(rollout.config).values

    def work(v):
        return batch(rollout, v[None], steps).tool_work()[0]

    def work_batch(stack):
        return batch(rollout, stack, steps).tool_work()

    sweep = check_gradient(work, values, tol=TOL, steps=(1e-4, 1e-5, 1e-6),
                           name="dJ/dp, 400 steps", fn_batch=work_batch)
    best = min(sweep, key=sweep.get)
    stack, _ = perturbation_stack(values, best)
    run = rolled_out_with_one_schedule(rollout, stack, steps)
    assert bool((run.broken[:, -1] == 5).all())
    ad = autograd_of(work, values)
    fd = central_fd_batched(work_batch, values, best)
    print(f"\n400 steps, best step {best:.0e}: {format_sweep(sweep)}")
    for index, name in enumerate(PARAMETER_ORDER):
        error = rel_error(ad[index:index + 1], fd[index:index + 1])
        print(f"  dJ/d{name:<17s} ad {float(ad[index]):+.6e}  fd {float(fd[index]):+.6e}  rel {error:.1e}")
        assert error < TOL, name


def test_checkpoint_keeps_the_gradient_and_frees_the_backward_memory(rollout):
    steps = STEPS_WITHOUT_FAILURE
    values = DiffParams.from_config(rollout.config).values
    result = {}
    for use_checkpoint in (False, True):
        leaf = values.clone().requires_grad_(True)
        work = batch(rollout, leaf[None], steps, checkpoint=use_checkpoint).tool_work()[0]
        (gradient,) = torch.autograd.grad(work, leaf)
        retained = 0

        def pack(tensor):
            nonlocal retained
            retained += tensor.numel() * tensor.element_size()
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            batch(rollout, leaf[None], steps, checkpoint=use_checkpoint).tool_work()
        result[use_checkpoint] = (float(work), gradient, retained)
    full, kept = result[False], result[True]
    print(f"\nsaved tensors: full {full[2] / 2**20:.1f} MiB, checkpointed "
          f"{kept[2] / 2**20:.2f} MiB (ratio {full[2] / kept[2]:.0f}x)")
    assert kept[2] * 2 <= full[2]
    assert kept[0] == full[0]
    assert float((kept[1] - full[1]).abs().max()) <= 1e-13 * float(full[1].abs().max())


def test_batched_rollout_is_the_rollouts_of_its_members(rollout):
    values = DiffParams.from_config(rollout.config).values
    factors = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                            [1.0, 1.1, 1.0, 1.0, 1.0, 1.05],
                            [1.0, 1.0, 0.9, 1.2, 0.95, 1.0]])
    members = values * factors
    run = batch(rollout, members, STEPS_WITHOUT_FAILURE)
    for index in range(len(members)):
        alone = single(rollout, members[index], STEPS_WITHOUT_FAILURE)
        for a, b in ((run.positions[index], alone.positions),
                     (run.reaction[index], alone.reaction)):
            assert float((a - b).abs().max()) <= 1e-12 * float(b.abs().max())


def test_load_on_a_frozen_particle_has_exactly_zero_gradient(rollout):
    steps = STEPS_WITHOUT_FAILURE
    values = DiffParams.from_config(rollout.config).values
    particles = len(rollout.fixed)
    loads = torch.zeros(1, particles, 2, dtype=torch.float64, requires_grad=True)
    work = batch(rollout, values[None], steps, external=loads).tool_work()[0]
    (gradient,) = torch.autograd.grad(work, loads)
    assert bool((gradient[0, rollout.fixed] == 0).all())
    assert float(gradient[0, ~rollout.fixed].abs().max()) > 0

    # The same load one particle over (free, nearest to the tool) is a gradient.
    free = (~rollout.fixed).nonzero().flatten()
    target = free[((rollout.initial_positions[free] - rollout.tool_origin)
                   .norm(dim=1)).argmin()]
    unit = torch.zeros(1, particles, 2, dtype=torch.float64)
    unit[0, target, 1] = 1.0

    def loaded(stack):
        external = unit * stack[:, 0].reshape(-1, 1, 1)
        return batch(rollout, values[None].expand(len(stack), -1), steps,
                     external=external).tool_work()

    sweep = check_gradient(
        lambda load: loaded(load[None])[0], torch.tensor([50.0], dtype=torch.float64),
        tol=1e-6, steps=(1e-3, 1e-4, 1e-5), name="dJ/d(load on a free particle)",
        fn_batch=loaded)
    print(f"\ndJ/d(load on particle {int(target)}): {format_sweep(sweep)}")


def test_contact_parameters_are_recovered_from_a_tool_force_record(rollout):
    steps = STEPS_WITHOUT_FAILURE
    nominal = DiffParams.from_config(rollout.config).values
    free = [PARAMETER_ORDER.index("contact_stiffness"), PARAMETER_ORDER.index("contact_damping")]
    truth = nominal.clone()
    truth[free] = torch.tensor([1500.0, 8.0], dtype=torch.float64)
    with torch.no_grad():
        record = batch(rollout, truth[None], steps).reaction[0]

    def residual(estimate):
        values = nominal.clone()
        values[free] = estimate
        reaction = batch(rollout, values[None], steps).reaction[0]
        return ((reaction - record) * rollout.dt ** 0.5).reshape(-1)

    estimate = nominal[free].clone()
    norms = []
    for _ in range(5):
        jacobian = torch.func.jacfwd(residual)(estimate)
        remaining = residual(estimate).detach()
        norms.append(float(remaining.norm()))
        step = torch.linalg.lstsq(jacobian, remaining.unsqueeze(1)).solution.squeeze(1)
        estimate = (estimate - step).detach()
        if norms[-1] < 1e-13:
            break
    print(f"\nGauss-Newton residual {' -> '.join(f'{n:.2e}' for n in norms)}; "
          f"identified {estimate.tolist()} truth {truth[free].tolist()}")
    assert norms[-1] < 1e-12 * norms[0]
    assert float(((estimate - truth[free]) / truth[free]).abs().max()) < 1e-9


# -- interface --------------------------------------------------------------
def test_parameters_follow_the_declared_order(rollout):
    values = DiffParams.from_config(rollout.config, requires_grad=True)
    assert values.values.tolist() == [getattr(rollout.config, name) for name in PARAMETER_ORDER]
    assert values.values.requires_grad and values.values.dtype == torch.float64


def test_rollout_rejects_what_it_does_not_model(rollout):
    config = rollout.config
    values = DiffParams.from_config(config).values
    strains = dict(breaking_strain=config.breaking_strain, shear_breaking_strain=config.shear_breaking_strain)
    with pytest.raises(ValueError, match=r"\(B, 6\)"):
        rollout.rollout_batch(values[:5], 1, **strains)
    with pytest.raises(ValueError, match="one parameter vector"):
        rollout.rollout(DiffParams(values[None].expand(2, -1), **strains), 1)
    with pytest.raises(ValueError, match="external forces"):
        rollout.rollout_batch(values[None], 1, external=torch.zeros(1, 3, 2), **strains)
    with pytest.raises(NotImplementedError, match="circular tool"):
        Rollout(IceDEM(config, hull_profile=torch.tensor([[0.0, 0.0], [1.0, 0.0]]),
                       hull_velocity=(0.0, -1.0)))
