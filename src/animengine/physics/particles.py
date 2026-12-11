from collections.abc import Callable
from typing import overload

import numpy as np
from numpy.typing import NDArray

from .boundaries import CircularBoundary, RectangularBoundary
from .events import CircularWallCollision, WallCollision
from .integrators import Integrator, forward_euler, velocity_verlet

ParticleArray = NDArray[np.float64]
Acceleration = Callable[[ParticleArray], ParticleArray]
_MAX_ACCELERATED_STEP = 1.0 / 240.0
_MAX_CONTACT_STEP = 1.0 / 960.0


def _particle_array(name: str, values, shape: tuple[int, ...] | None = None) -> ParticleArray:
    array = np.array(values, dtype=np.float64, copy=True)
    if array.ndim != 2 or array.shape[1] != 2 or (shape is not None and array.shape != shape):
        raise ValueError(f"{name} must have shape {shape or '(N, 2)'}, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


class ParticleState:
    """Positions, velocities and accelerations in world units, as float64 (N, 2) arrays."""

    def __init__(self, positions, velocities, accelerations=None) -> None:
        self.positions = _particle_array("positions", positions)
        self.velocities = _particle_array("velocities", velocities, self.positions.shape)
        if accelerations is None:
            self.accelerations = np.zeros_like(self.positions)
        else:
            self.accelerations = _particle_array(
                "accelerations", accelerations, self.positions.shape
            )


def zero_acceleration(positions: ParticleArray) -> ParticleArray:
    return np.zeros_like(positions)


class ParticleSimulation:
    """Advance a particle state with position-dependent acceleration and optional walls.

    The acceleration callback receives positions and returns an (N, 2) array. It may be
    evaluated outside the walls when a numerical step crosses one. With walls and an
    acceleration callback, motion is subdivided into intervals of at most 1/240 seconds
    (1/960 during contact) to resolve impacts and contact. Velocity Verlet gives exact
    free-flight trajectories for constant acceleration; position-dependent forces and
    sustained contact are numerically approximated. Explicit Euler also approximates
    constant acceleration.
    Other integrators use a quadratic approximation to the path between impacts.
    """

    @overload
    def __init__(
        self,
        state: ParticleState,
        *,
        acceleration: Acceleration = zero_acceleration,
        integrator: Integrator = velocity_verlet,
        boundary: RectangularBoundary | None = None,
        on_collision: Callable[[WallCollision], None] | None = None,
    ) -> None: ...

    @overload
    def __init__(
        self,
        state: ParticleState,
        *,
        acceleration: Acceleration = zero_acceleration,
        integrator: Integrator = velocity_verlet,
        boundary: CircularBoundary,
        on_collision: Callable[[CircularWallCollision], None] | None = None,
    ) -> None: ...

    def __init__(
        self,
        state: ParticleState,
        *,
        acceleration: Acceleration = zero_acceleration,
        integrator: Integrator = velocity_verlet,
        boundary: RectangularBoundary | CircularBoundary | None = None,
        on_collision: Callable[..., None] | None = None,
    ) -> None:
        if not callable(acceleration) or not callable(integrator):
            raise TypeError("acceleration and integrator must be callable")
        self.state = state
        self.acceleration = acceleration
        self.integrator = integrator
        self.boundary = boundary
        if on_collision is not None and not callable(on_collision):
            raise TypeError("on_collision must be callable")
        self.on_collision = on_collision
        self.time = 0.0
        if boundary is not None:
            boundary.validate_positions(state.positions)
        self.state.accelerations[:] = self._acceleration_at(state.positions)

    def _acceleration_at(self, positions: ParticleArray) -> ParticleArray:
        return _particle_array("acceleration", self.acceleration(positions.copy()), positions.shape)

    def _accelerated_step(self, positions, velocities, dt):
        boundary = self.boundary
        if boundary is None:
            raise RuntimeError("accelerated wall solver requires a boundary")
        elapsed = 0.0
        events = []
        steps = 0
        while elapsed < dt:
            remaining = dt - elapsed
            acceleration = self._acceleration_at(positions)
            contacts = boundary._contacts(positions, velocities, acceleration)
            interval = min(remaining, _MAX_CONTACT_STEP if contacts else _MAX_ACCELERATED_STEP)
            if contacts:
                interval = min(interval, boundary._contact_step_limit(velocities, contacts))
            if interval <= 0 or elapsed + interval == elapsed:
                raise ValueError("contact step is too small to resolve")
            constrained = boundary._constrain_acceleration(
                positions, velocities, acceleration, contacts
            )
            path_acceleration = (
                np.zeros_like(constrained) if self.integrator is forward_euler else constrained
            )
            hits = boundary._first_impacts(
                positions, velocities, path_acceleration, interval, contacts
            )
            first = min((hit.time for hit in hits), default=interval)
            selected = [hit for hit in hits if abs(hit.time - first) <= 1e-10 * interval]

            if first > 0:
                old_velocities = velocities

                def acceleration_at_end(
                    end_positions, old_velocities=old_velocities, constrained=constrained,
                    first=first, contacts=contacts,
                ):
                    raw = self._acceleration_at(end_positions)
                    estimate = old_velocities + constrained * first
                    return boundary._constrain_acceleration(end_positions, estimate, raw, contacts)

                positions, velocities, integrated_accelerations = self.integrator(
                    positions, velocities, constrained, first, acceleration_at_end
                )
                positions = _particle_array("integrated positions", positions)
                velocities = _particle_array("integrated velocities", velocities, positions.shape)
                _particle_array(
                    "integrated accelerations", integrated_accelerations, positions.shape
                )
                raw_acceleration = self._acceleration_at(positions)
                boundary._project_contacts(positions, velocities, raw_acceleration, contacts)
                positions = _particle_array("contact positions", positions, positions.shape)
                velocities = _particle_array("contact velocities", velocities, positions.shape)
                next_elapsed = elapsed + first
                if next_elapsed == elapsed:
                    raise ValueError("collision step is too small to resolve")
                elapsed = next_elapsed

            boundary._project_impacts(positions, selected)
            reflected = False
            for hit in selected:
                particle = hit.particle
                normal = hit.normal
                normal_speed = float(np.dot(velocities[particle], normal))
                if normal_speed <= 0:
                    raise ValueError(
                        "impact trajectory disagrees with velocity; use a smaller timestep"
                    )
                if self.on_collision is not None:
                    events.append(boundary._impact_event(
                        hit, positions[particle], velocities[particle], self.time + elapsed
                    ))
                velocities[particle] -= 2 * normal_speed * normal
                reflected = True

            steps += 1
            if steps > 1_000_000:
                raise ValueError("too many integration or collision steps")
            if first == 0 and not reflected:
                raise ValueError("cannot resolve a zero-time boundary impact")

        boundary.validate_positions(positions)
        events.sort(key=lambda event: (event.time, event.particle))
        return positions, velocities, events

    def step(self, dt: float) -> None:
        if not np.isfinite(dt) or dt < 0:
            raise ValueError("dt must be finite and non-negative")
        if dt == 0:
            return
        new_time = self.time + dt
        if not np.isfinite(new_time):
            raise ValueError("simulation time is too large")

        positions = _particle_array("positions", self.state.positions)
        velocities = _particle_array("velocities", self.state.velocities, positions.shape)
        if self.state.accelerations.shape != positions.shape:
            raise ValueError("state accelerations must match positions")
        if self.boundary is not None:
            self.boundary.validate_positions(positions)

        if self.boundary is not None and self.acceleration is not zero_acceleration:
            positions, velocities, collisions = self._accelerated_step(positions, velocities, dt)
            accelerations = self._acceleration_at(positions)
            self.state.positions[:] = positions
            self.state.velocities[:] = velocities
            self.state.accelerations[:] = accelerations
            self.time = new_time
            if self.on_collision is not None:
                for event in collisions:
                    self.on_collision(event)
            return

        acceleration = self._acceleration_at(positions)
        new_positions, new_velocities, new_accelerations = self.integrator(
            positions, velocities, acceleration, dt, self._acceleration_at
        )
        new_positions = _particle_array("integrated positions", new_positions, positions.shape)
        new_velocities = _particle_array("integrated velocities", new_velocities, positions.shape)
        new_accelerations = _particle_array(
            "integrated accelerations", new_accelerations, positions.shape
        )
        collisions: list[WallCollision] | list[CircularWallCollision] = []
        if self.boundary is not None:
            new_positions, new_velocities, collisions = self.boundary.resolve_step(
                positions, new_positions, new_velocities, dt, self.time,
                self.on_collision is not None,
            )
            new_positions = _particle_array("resolved positions", new_positions, positions.shape)
            new_velocities = _particle_array("resolved velocities", new_velocities, positions.shape)
            new_accelerations = self._acceleration_at(new_positions)

        self.state.positions[:] = new_positions
        self.state.velocities[:] = new_velocities
        self.state.accelerations[:] = new_accelerations
        self.time = new_time
        if self.on_collision is not None:
            for event in collisions:
                self.on_collision(event)
