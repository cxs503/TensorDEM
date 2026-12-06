"""Differentiable rollout of the bonded disk lattice of :mod:`tensordem.dem`.

:class:`tensordem.dem.IceDEM` is a forward simulator: it updates its state in
place under ``torch.no_grad``, so nothing it computes can be differentiated
through.  This module expresses the same force law and the same semi-implicit
Euler step as pure functions of ``(state, parameters)`` and rolls them out
without in-place updates, so that an objective on the trajectory can be
differentiated with respect to the physical parameters by reverse-mode
autodiff -- the discrete adjoint of the scheme -- with an optional activation
checkpoint per step for long rollouts.  Several parameter vectors can be rolled
out as one batch, which is how the finite-difference checks evaluate a whole
sweep for the price of one rollout.

Bond failure is a discrete event.  The rollout decides it from the current
state under ``no_grad`` and carries the decision forward as a constant: the
gradient is the sensitivity of the objective under a fixed sequence of failures
(a subgradient of the piecewise smooth trajectory map).  It agrees with a
finite difference as long as the perturbation does not move a failure event.
``dt`` is a constant of the rollout (the forward solver's time step), not a
function of the parameters.  The tool keeps the forward solver's initial
clearance above the lattice whatever its radius, as it does when the radius
is set in :class:`tensordem.dem.DEMConfig`.

Example -- sensitivity of the tool work to the six contact parameters::

    model = IceDEM(DEMConfig())
    params = DiffParams.from_config(model.config, requires_grad=True)
    run = Rollout(model).rollout(params, steps=200, checkpoint=True)
    run.tool_work().backward()          # params.values.grad

Equivalence with the forward solver (same forces, same trajectory to the bit)
is pinned by ``tests/test_diff_rollout.py``.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.checkpoint import checkpoint

from .dem import DEMConfig, IceDEM

__all__ = ["DiffParams", "PARAMETER_ORDER", "Rollout", "Trajectory"]

PARAMETER_ORDER = ("bond_stiffness", "contact_stiffness", "contact_damping",
                   "drag", "tool_radius", "tool_speed")


@dataclass(frozen=True)
class DiffParams:
    """Contact parameters as one float64 vector, ``(6,)`` or batched ``(B, 6)``.

    ``values`` follows :data:`PARAMETER_ORDER`; the failure strains are kept
    apart because they only enter the discrete failure decision and therefore
    have no gradient by construction.
    """

    values: torch.Tensor
    breaking_strain: float
    shear_breaking_strain: float

    @classmethod
    def from_config(cls, config: DEMConfig, *, requires_grad: bool = False) -> DiffParams:
        values = torch.tensor([getattr(config, name) for name in PARAMETER_ORDER],
                              dtype=torch.float64, requires_grad=requires_grad)
        return cls(values, float(config.breaking_strain), float(config.shear_breaking_strain))

    def __getitem__(self, name: str) -> torch.Tensor:
        """One parameter for every batch member, ``(B,)`` (or a scalar when unbatched)."""
        return self.values[..., PARAMETER_ORDER.index(name)]

    def with_values(self, values: torch.Tensor) -> DiffParams:
        return DiffParams(values, self.breaking_strain, self.shear_breaking_strain)


@dataclass(frozen=True)
class Trajectory:
    """States after each step (``steps + 1`` entries) and per-step diagnostics.

    A single rollout has no leading batch dimension; :meth:`Rollout.rollout_batch`
    returns the same structure with a leading ``B``.
    """

    positions: torch.Tensor        # (..., steps + 1, N, 2)
    velocities: torch.Tensor       # (..., steps + 1, N, 2)
    reaction: torch.Tensor         # (..., steps, 2)   ice-on-tool force at each step
    alive: torch.Tensor            # (..., steps, P)   bond state used by each step
    bonded: torch.Tensor           # (P,)              pairs that start bonded
    dt: float
    tool_velocity: torch.Tensor    # (..., 2)

    @property
    def steps(self) -> int:
        return self.reaction.shape[-2]

    @property
    def broken(self) -> torch.Tensor:
        """Number of broken bonds after each step, ``(..., steps)``."""
        return (self.bonded & ~self.alive).sum(dim=-1)

    def tool_work(self) -> torch.Tensor:
        """Work the tool does on the ice over the rollout [J]."""
        return -(self.reaction * self.tool_velocity[..., None, :]).sum(dim=-1).sum(dim=-1) * self.dt

    def squeeze_batch(self) -> Trajectory:
        """Drop a leading batch dimension of size one."""
        return Trajectory(self.positions[0], self.velocities[0], self.reaction[0],
                          self.alive[0], self.bonded, self.dt, self.tool_velocity[0])


class Rollout:
    """Functional counterpart of an :class:`IceDEM` instance (circular tool)."""

    def __init__(self, model: IceDEM) -> None:
        if model.hull_profile is not None:
            raise NotImplementedError("the differentiable rollout supports the circular tool only")
        config = model.config
        self.config = config
        self.dt = float(model.dt)
        self.mass = config.mass
        self.radius = config.radius
        self.fixed = model.fixed.clone()
        self.initial_positions = model.positions.clone()
        self.velocities0 = model.velocities.clone()
        self.pairs = model.pairs.clone()
        self.bonded = model.bonded.clone()
        self.bond_indices = model.bond_indices.clone()
        self.rest_lengths = model.rest_lengths.clone()
        self.initial_normals = model.initial_normals.clone()
        # The forward solver starts the tool ``tool_gap`` above the lattice; the
        # rollout keeps that clearance when the tool radius is a parameter, so
        # the centre line is stored without the radius.
        self.tool_origin = model.tool_start - torch.tensor(
            (0.0, config.tool_radius), dtype=torch.float64)
        self.alive0 = model.alive.clone()
        # The least-squares deformation gradient of the shear measure is
        # linear in the current positions; its constant part is pre-inverted.
        i, j = self.bond_indices.T
        reference = model.reference_bond_vectors
        n = len(self.initial_positions)
        covariance = torch.zeros((n, 2, 2), dtype=torch.float64)
        covariance.index_add_(0, i, reference[:, :, None] * reference[:, None, :])
        covariance.index_add_(0, j, reference[:, :, None] * reference[:, None, :])
        self._deformation_inverse = torch.linalg.pinv(covariance)

    # -- state ---------------------------------------------------------------
    def initial_state(self, batch: int = 1) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        expand = (batch,) + (-1,) * self.initial_positions.ndim
        return (self.initial_positions.expand(expand).clone(),
                self.velocities0.expand(expand).clone(),
                self.alive0.unsqueeze(0).expand(batch, -1).clone())

    # -- forces --------------------------------------------------------------
    def _shear(self, positions: torch.Tensor) -> torch.Tensor:
        """Rotation-invariant local shear strain of every particle, ``(..., N)``."""
        i, j = self.bond_indices.T
        reference = self.initial_positions[j] - self.initial_positions[i]
        current = positions[..., j, :] - positions[..., i, :]          # (..., B, 2)
        batch = current.shape[:-2]
        cross = torch.zeros(batch + (positions.shape[-2], 2, 2), dtype=positions.dtype)
        outer = current.unsqueeze(-1) * reference[:, None, :]
        cross.index_add_(-3, i, outer)
        cross.index_add_(-3, j, outer)
        deformation = cross @ self._deformation_inverse
        strain = 0.5 * (deformation.transpose(-2, -1) @ deformation
                        - torch.eye(2, dtype=positions.dtype))
        return torch.sqrt((strain[..., 0, 0] - strain[..., 1, 1]).square()
                          + 4.0 * strain[..., 0, 1].square())

    def _survivors(self, positions: torch.Tensor, alive: torch.Tensor,
                   params: DiffParams) -> torch.Tensor:
        """Bond state after this step's failures (a boolean constant)."""
        with torch.no_grad():
            extension = torch.linalg.vector_norm(
                positions[..., self.bond_indices[:, 1], :]
                - positions[..., self.bond_indices[:, 0], :], dim=-1) \
                - self.rest_lengths[self.bonded]
            local = self._shear(positions.detach())
            bond_shear = 0.5 * (local[..., self.bond_indices[:, 0]]
                                + local[..., self.bond_indices[:, 1]])
            failed = (extension / self.rest_lengths[self.bonded] > params.breaking_strain) \
                | (bond_shear > params.shear_breaking_strain)
            alive = alive.clone()
            alive[..., self.bonded] &= ~failed
        return alive

    def forces(self, positions: torch.Tensor, velocities: torch.Tensor,
               alive: torch.Tensor, params: DiffParams, time: float,
               external: torch.Tensor | None = None
               ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forces at ``time`` on a batched ``(B, N, 2)`` state; ``(force, reaction, new alive)``.

        ``params`` carries a ``(B, 6)`` parameter vector, one row per state.
        ``reaction`` is the ice-on-tool force, ``(B, 2)``.
        """
        if params.values.ndim != 2:
            raise ValueError("forces takes a batched (B, 6) parameter vector")
        alive = self._survivors(positions, alive, params)
        k_bond, k_contact, c_contact, drag, tool_radius, tool_speed = (
            params[name][:, None] for name in PARAMETER_ORDER)              # (B, 1)
        i, j = self.pairs.T
        delta = positions[..., j, :] - positions[..., i, :]
        distance = torch.linalg.vector_norm(delta, dim=-1)
        normal = delta / distance.clamp_min(torch.finfo(delta.dtype).eps)[..., None]
        normal = torch.where((distance > 0)[..., None], normal, self.initial_normals)
        extension = distance - self.rest_lengths
        normal_speed = ((velocities[..., j, :] - velocities[..., i, :]) * normal).sum(dim=-1)
        overlap = (2.0 * self.radius - distance).clamp_min(0.0)
        repulsion = (k_contact * overlap - c_contact * normal_speed).clamp_min(0.0)
        repulsion = torch.where((overlap > 0.0) & ~alive, repulsion, torch.zeros_like(repulsion))
        magnitude = torch.where(alive, k_bond * extension, -repulsion)
        pair_force = magnitude[..., None] * normal
        force = -drag[..., None] * velocities
        force = force.index_add(-2, i, pair_force).index_add(-2, j, -pair_force)

        speed = tool_speed[:, 0]                                          # (B,)
        tool_velocity = torch.stack((torch.zeros_like(speed), -speed), dim=-1)
        tool_centre = self.tool_origin + torch.stack(
            (torch.zeros_like(speed), tool_radius[:, 0]), dim=-1)         # (B, 2)
        tool = tool_centre + time * tool_velocity
        tool_delta = positions - tool[:, None, :]
        tool_distance = torch.linalg.vector_norm(tool_delta, dim=-1)
        tool_normal = tool_delta / tool_distance.clamp_min(torch.finfo(delta.dtype).eps)[..., None]
        fallback = torch.zeros_like(tool_normal)
        fallback[..., 1] = -1.0
        tool_normal = torch.where((tool_distance > 0)[..., None], tool_normal, fallback)
        tool_overlap = (self.radius + tool_radius - tool_distance).clamp_min(0.0)
        closing = ((velocities - tool_velocity[:, None, :]) * tool_normal).sum(dim=-1)
        tool_magnitude = (k_contact * tool_overlap - c_contact * closing).clamp_min(0.0)
        tool_magnitude = torch.where(tool_overlap > 0.0, tool_magnitude,
                                     torch.zeros_like(tool_magnitude))
        tool_force = tool_magnitude[..., None] * tool_normal
        reaction = -tool_force.sum(dim=-2)
        force = force + tool_force
        if external is not None:
            force = force + external
        return force, reaction, alive

    # -- one step ------------------------------------------------------------
    def step(self, positions: torch.Tensor, velocities: torch.Tensor,
             alive: torch.Tensor, values: torch.Tensor, time: float,
             breaking_strain: float, shear_breaking_strain: float,
             external: torch.Tensor | None) -> tuple[torch.Tensor, ...]:
        """Semi-implicit Euler step from ``time`` on ``(B, N, 2)``; ``values`` is ``(B, 6)``.

        The parameters are passed as a tensor (not as :class:`DiffParams`) so
        that the step can be wrapped in an activation checkpoint.
        """
        params = DiffParams(values, breaking_strain, shear_breaking_strain)
        force, reaction, alive = self.forces(positions, velocities, alive, params, time, external)
        new_velocities = velocities + self.dt * force / self.mass
        fixed = self.fixed[..., None]
        new_velocities = torch.where(fixed, torch.zeros_like(new_velocities), new_velocities)
        new_positions = positions + self.dt * new_velocities
        new_positions = torch.where(fixed, self.initial_positions, new_positions)
        return new_positions, new_velocities, alive, reaction

    def _advance(self, positions, velocities, alive, params, time, external, use_checkpoint):
        values = params.values
        strains = (params.breaking_strain, params.shear_breaking_strain)
        if not use_checkpoint or not torch.is_grad_enabled() or not values.requires_grad:
            return self.step(positions, velocities, alive, values, time, *strains, external)
        return checkpoint(self.step, positions, velocities, alive, values, time, *strains, external,
                          use_reentrant=False)

    # -- trajectories --------------------------------------------------------
    def rollout_batch(self, values: torch.Tensor, steps: int, *, breaking_strain: float,
                      shear_breaking_strain: float, checkpoint: bool = False,
                      external: torch.Tensor | None = None) -> Trajectory:
        """Roll ``B`` parameter vectors ``(B, 6)`` out together."""
        params = DiffParams(values, breaking_strain, shear_breaking_strain)
        if values.ndim != 2 or values.shape[1] != len(PARAMETER_ORDER):
            raise ValueError(f"values must have shape (B, {len(PARAMETER_ORDER)}), "
                             f"got {tuple(values.shape)}")
        positions, velocities, alive = self.initial_state(len(values))
        if external is not None and tuple(external.shape) != tuple(positions.shape):
            raise ValueError(f"external forces must have shape {tuple(positions.shape)} "
                             f"(one (N, 2) load per batch member), got {tuple(external.shape)}")
        history_pos, history_vel = [positions], [velocities]
        history_reaction, history_alive = [], []
        time = 0.0                       # accumulated like IceDEM.time, to the bit
        for step in range(steps):
            positions, velocities, alive, reaction = self._advance(
                positions, velocities, alive, params, time, external, checkpoint)
            time += self.dt
            history_pos.append(positions)
            history_vel.append(velocities)
            history_reaction.append(reaction)
            history_alive.append(alive)
        speed = params["tool_speed"]
        tool_velocity = torch.stack((torch.zeros_like(speed), -speed), dim=-1)
        return Trajectory(torch.stack(history_pos, dim=-3), torch.stack(history_vel, dim=-3),
                          torch.stack(history_reaction, dim=-2), torch.stack(history_alive, dim=-2),
                          self.bonded, self.dt, tool_velocity)

    def rollout(self, params: DiffParams, steps: int, *, checkpoint: bool = False,
                external: torch.Tensor | None = None) -> Trajectory:
        """Roll one parameter vector out; the result has no batch dimension."""
        if params.values.ndim != 1:
            raise ValueError("rollout takes one parameter vector; use rollout_batch for several")
        run = self.rollout_batch(params.values.unsqueeze(0), steps,
                                 breaking_strain=params.breaking_strain,
                                 shear_breaking_strain=params.shear_breaking_strain,
                                 checkpoint=checkpoint, external=external)
        return run.squeeze_batch()
