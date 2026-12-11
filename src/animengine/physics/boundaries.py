from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .events import CircularWallCollision, WallCollision

Array = NDArray[np.float64]
_CONTACT_TOLERANCE = 64 * np.finfo(np.float64).eps


@dataclass(frozen=True)
class _Impact:
    time: float
    particle: int
    normal: Array
    axis: Literal[0, 1] | None = None
    side: Literal["lower", "upper"] | None = None


def _outward_roots(coefficients: list[float]) -> list[float]:
    """Find outward crossings of a polynomial on the normalized interval [0, 1]."""
    polynomial = np.asarray(coefficients, dtype=np.float64)
    if not np.all(np.isfinite(polynomial)):
        raise ValueError("trajectory is too large to resolve")
    while len(polynomial) > 1 and polynomial[-1] == 0:
        polynomial = polynomial[:-1]
    if len(polynomial) == 1:
        return []
    roots = np.polynomial.polynomial.polyroots(polynomial)
    derivative = np.polynomial.polynomial.polyder(polynomial)
    tolerance = 1e-7 * np.max(np.abs(polynomial[1:]))
    result = []
    for root in roots:
        if abs(root.imag) > 1e-9 or root.real < -1e-10 or root.real > 1 + 1e-10:
            continue
        t = float(np.clip(root.real, 0, 1))
        if np.polynomial.polynomial.polyval(t, derivative) > tolerance:
            result.append(t)
    return result


def _vectors(name: str, values) -> Array:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite array with shape (N, 2)")
    return array


def _step_arrays(
    positions: Array, endpoints: Array, velocities: Array, dt: float, start_time: float,
) -> tuple[Array, Array, Array]:
    positions = _vectors("positions", positions)
    endpoints = _vectors("endpoints", endpoints)
    velocities = _vectors("velocities", velocities)
    if endpoints.shape != positions.shape or velocities.shape != positions.shape:
        raise ValueError("endpoints and velocities must match positions")
    if not np.isfinite(dt) or dt <= 0 or not np.isfinite(start_time):
        raise ValueError("dt must be positive and times must be finite")
    return positions, endpoints, velocities


class RectangularBoundary:
    """Elastic walls for point centers, with lower and upper corners in world coordinates.

    ``resolve_step`` folds free-motion endpoints, including multiple wall crossings.
    ``ParticleSimulation`` additionally resolves accelerated impacts and wall contact.
    """

    def __init__(self, lower, upper) -> None:
        self.lower = np.array(lower, dtype=np.float64, copy=True)
        self.upper = np.array(upper, dtype=np.float64, copy=True)
        if self.lower.shape != (2,) or self.upper.shape != (2,):
            raise ValueError("boundary corners must have shape (2,)")
        if (not np.all(np.isfinite(self.lower)) or not np.all(np.isfinite(self.upper))
                or np.any(self.upper <= self.lower)):
            raise ValueError("boundary corners must be finite and upper must exceed lower")
        with np.errstate(over="ignore"):
            if not np.all(np.isfinite(2.0 * (self.upper - self.lower))):
                raise ValueError("boundary width is too large")

    def validate_positions(self, positions: Array) -> None:
        positions = _vectors("positions", positions)
        if np.any(positions < self.lower) or np.any(positions > self.upper):
            raise ValueError("particle positions must be inside the boundary")

    def _contacts(self, positions: Array, velocities: Array, accelerations: Array):
        contacts = []
        for i, (position, velocity, acceleration) in enumerate(
            zip(positions, velocities, accelerations, strict=True)
        ):
            for axis in (0, 1):
                for sign, wall in ((-1, self.lower[axis]), (1, self.upper[axis])):
                    position_scale = max(abs(position[axis]), abs(wall), np.finfo(float).tiny)
                    velocity_scale = max(np.hypot(*velocity), np.finfo(float).tiny)
                    if (abs(position[axis] - wall) <= _CONTACT_TOLERANCE * position_scale
                            and abs(velocity[axis])
                            <= _CONTACT_TOLERANCE * velocity_scale
                            and sign * acceleration[axis] > 0):
                        contacts.append((i, axis, sign))
        return contacts

    def _constrain_acceleration(self, positions, velocities, accelerations, contacts):
        result = accelerations.copy()
        for particle, axis, sign in contacts:
            if sign * result[particle, axis] > 0:
                result[particle, axis] = 0
        return result

    def _contact_step_limit(self, velocities, contacts):
        return np.inf

    def _project_contacts(self, positions, velocities, accelerations, contacts):
        for particle, axis, sign in contacts:
            wall = self.upper[axis] if sign > 0 else self.lower[axis]
            positions[particle, axis] = wall
            if sign * velocities[particle, axis] >= 0 or sign * accelerations[particle, axis] > 0:
                velocities[particle, axis] = 0

    def _first_impacts(self, positions, velocities, accelerations, dt, contacts):
        hits = []
        active = set(contacts)
        for particle, (position, velocity, acceleration) in enumerate(
            zip(positions, velocities, accelerations, strict=True)
        ):
            for axis in (0, 1):
                for sign, wall in ((-1, self.lower[axis]), (1, self.upper[axis])):
                    if (particle, axis, sign) in active:
                        continue
                    coefficients = [
                        sign * (position[axis] - wall),
                        sign * velocity[axis] * dt,
                        sign * 0.5 * acceleration[axis] * dt * dt,
                    ]
                    normal = np.zeros(2)
                    normal[axis] = sign
                    for fraction in _outward_roots(coefficients):
                        hits.append(_Impact(fraction * dt, particle, normal, axis,
                                            "upper" if sign > 0 else "lower"))
        return hits

    def _impact_event(self, impact, position, velocity, time):
        return WallCollision(time=time, particle=impact.particle,
                             position=(float(position[0]), float(position[1])),
                             axis=impact.axis, side=impact.side,
                             speed=abs(float(np.dot(velocity, impact.normal))))

    def _project_impacts(self, positions, impacts):
        for impact in impacts:
            axis = impact.axis
            positions[impact.particle, axis] = (
                self.upper[axis] if impact.side == "upper" else self.lower[axis]
            )

    def resolve(self, positions: Array, velocities: Array) -> tuple[Array, Array]:
        """Fold unconstrained endpoints and reflect velocity, including exact wall hits."""
        positions = _vectors("positions", positions)
        velocities = _vectors("velocities", velocities)
        if velocities.shape != positions.shape:
            raise ValueError("velocities must match positions")
        width = self.upper - self.lower
        with np.errstate(over="ignore", invalid="ignore"):
            phase = np.remainder(positions - self.lower, 2.0 * width)
        if not np.all(np.isfinite(phase)):
            raise ValueError("particle displacement is too large to resolve")
        reflected = phase > width
        result_positions = self.lower + np.where(reflected, 2.0 * width - phase, phase)
        result_positions = np.clip(result_positions, self.lower, self.upper)
        result_velocities = np.where(reflected, -velocities, velocities)
        result_velocities = np.where(phase == 0, np.abs(result_velocities), result_velocities)
        result_velocities = np.where(phase == width, -np.abs(result_velocities), result_velocities)
        return result_positions, result_velocities

    def resolve_step(
        self, positions: Array, endpoints: Array, velocities: Array, dt: float,
        start_time: float, collect_collisions: bool = False,
    ) -> tuple[Array, Array, list[WallCollision]]:
        """Resolve free-motion endpoints and velocities from the starting positions.

        Return corrected positions, velocities, and optionally collision events. Times are
        specified by the positive step length `dt` and absolute `start_time`.
        """
        positions, endpoints, velocities = _step_arrays(
            positions, endpoints, velocities, dt, start_time
        )
        self.validate_positions(positions)
        collisions = (
            self.collisions(positions, endpoints, dt, start_time) if collect_collisions else []
        )
        resolved_positions, resolved_velocities = self.resolve(endpoints, velocities)
        return resolved_positions, resolved_velocities, collisions

    def collisions(
        self, positions: Array, endpoints: Array, dt: float, start_time: float,
    ) -> list[WallCollision]:
        """Find wall crossings along the straight segment of each unconstrained step."""
        positions = _vectors("positions", positions)
        endpoints = _vectors("endpoints", endpoints)
        if positions.shape != endpoints.shape:
            raise ValueError("endpoints must match positions")
        self.validate_positions(positions)
        if not np.isfinite(dt) or dt <= 0 or not np.isfinite(start_time):
            raise ValueError("dt must be positive and times must be finite")
        displacement = endpoints - positions
        if not np.all(np.isfinite(displacement)):
            raise ValueError("particle displacement is too large to resolve")

        width = self.upper - self.lower
        collisions = []
        for particle, (start, delta) in enumerate(zip(positions, displacement, strict=True)):
            for axis in (0, 1):
                distance = abs(delta[axis])
                if distance == 0:
                    continue
                first_upper = delta[axis] > 0
                first_distance = (
                    self.upper[axis] - start[axis] if first_upper
                    else start[axis] - self.lower[axis]
                )
                if first_distance > distance:
                    continue
                with np.errstate(over="ignore"):
                    crossings = (distance - first_distance) / width[axis]
                    speed = distance / dt
                if not np.isfinite(crossings) or crossings >= 100_000:
                    raise ValueError("too many wall collisions in one step")
                if not np.isfinite(speed):
                    raise ValueError("wall collision speed is too large")
                count = int(np.floor(crossings)) + 1
                for crossing in range(count):
                    fraction = (first_distance + crossing * width[axis]) / distance
                    phase = np.remainder(start + fraction * delta - self.lower, 2 * width)
                    impact = self.lower + np.where(phase > width, 2 * width - phase, phase)
                    is_upper = first_upper == (crossing % 2 == 0)
                    impact[axis] = self.upper[axis] if is_upper else self.lower[axis]
                    collisions.append(WallCollision(
                        time=float(start_time + fraction * dt),
                        particle=particle,
                        position=(float(impact[0]), float(impact[1])),
                        axis=axis,
                        side="upper" if is_upper else "lower",
                        speed=float(speed),
                    ))
        collisions.sort(key=lambda event: (event.time, event.particle, event.axis))
        return collisions


class CircularBoundary:
    """Elastic circular wall for particle centers, in world coordinates.

    ``resolve_step`` resolves free motion along a straight path, including multiple
    impacts; exactly tangential motion starting on the wall is undefined there.
    ``ParticleSimulation`` additionally resolves accelerated impacts and wall contact.
    """

    def __init__(self, radius: float, center=(0.0, 0.0)) -> None:
        self.center = np.array(center, dtype=np.float64, copy=True)
        if self.center.shape != (2,) or not np.all(np.isfinite(self.center)):
            raise ValueError("circle center must be finite 2D coordinates")
        self.radius = float(radius)
        if not np.isfinite(self.radius) or self.radius <= 0:
            raise ValueError("circle radius must be finite and positive")

    def validate_positions(self, positions: Array) -> None:
        positions = _vectors("positions", positions)
        with np.errstate(over="ignore", invalid="ignore"):
            relative = (positions - self.center) / self.radius
            distances = np.hypot(relative[:, 0], relative[:, 1])
        if not np.all(np.isfinite(distances)) or np.any(
            distances > 1.0 + 32 * np.finfo(np.float64).eps
        ):
            raise ValueError("particle positions must be inside the circular boundary")

    def _contacts(self, positions: Array, velocities: Array, accelerations: Array):
        contacts = []
        for i, (position, velocity, acceleration) in enumerate(
            zip(positions, velocities, accelerations, strict=True)
        ):
            relative = position - self.center
            distance = np.hypot(*relative)
            if distance == 0:
                continue
            normal = relative / distance
            normal_velocity = np.dot(velocity, normal)
            tangent_velocity = velocity - normal_velocity * normal
            reaction = (np.dot(acceleration, normal)
                        + np.dot(tangent_velocity, tangent_velocity) / self.radius)
            position_scale = max(
                self.radius, np.max(np.abs(self.center)), np.max(np.abs(position)),
                np.finfo(float).tiny,
            )
            velocity_scale = max(np.hypot(*velocity), np.finfo(float).tiny)
            if (abs(distance - self.radius) <= _CONTACT_TOLERANCE * position_scale
                    and abs(normal_velocity) <= _CONTACT_TOLERANCE * velocity_scale
                    and reaction > 0):
                contacts.append(i)
        return contacts

    def _constrain_acceleration(self, positions, velocities, accelerations, contacts):
        result = accelerations.copy()
        for particle in contacts:
            normal = positions[particle] - self.center
            normal /= np.hypot(*normal)
            velocity = velocities[particle]
            tangent = velocity - np.dot(velocity, normal) * normal
            reaction = np.dot(result[particle], normal) + np.dot(tangent, tangent) / self.radius
            if reaction > 0:
                result[particle] -= reaction * normal
        return result

    def _contact_step_limit(self, velocities, contacts):
        speeds = [np.hypot(*velocities[particle]) for particle in contacts]
        fastest = max(speeds, default=0.0)
        return 0.01 * self.radius / fastest if fastest > 0 else np.inf

    def _project_contacts(self, positions, velocities, accelerations, contacts):
        for particle in contacts:
            normal = positions[particle] - self.center
            normal /= np.hypot(*normal)
            positions[particle] = self.center + self.radius * normal
            velocity = velocities[particle]
            radial = np.dot(velocity, normal)
            tangent = velocity - radial * normal
            reaction = (
                np.dot(accelerations[particle], normal) + np.dot(tangent, tangent) / self.radius
            )
            if radial > 0 or reaction > 0:
                velocities[particle] = tangent

    def _first_impacts(self, positions, velocities, accelerations, dt, contacts):
        hits = []
        active = set(contacts)
        for particle, (position, velocity, acceleration) in enumerate(
            zip(positions, velocities, accelerations, strict=True)
        ):
            if particle in active:
                continue
            p = (position - self.center) / self.radius
            v = velocity * dt / self.radius
            a = 0.5 * acceleration * dt * dt / self.radius
            coefficients = [np.dot(p, p) - 1, 2 * np.dot(p, v),
                            np.dot(v, v) + 2 * np.dot(p, a),
                            2 * np.dot(v, a), np.dot(a, a)]
            for fraction in _outward_roots(coefficients):
                normal = p + fraction * v + fraction**2 * a
                normal /= np.hypot(*normal)
                hits.append(_Impact(fraction * dt, particle, normal))
        return hits

    def _impact_event(self, impact, position, velocity, time):
        return CircularWallCollision(
            time=time, particle=impact.particle,
            position=(float(position[0]), float(position[1])),
            normal=(float(impact.normal[0]), float(impact.normal[1])),
            speed=abs(float(np.dot(velocity, impact.normal))),
        )

    def _project_impacts(self, positions, impacts):
        for impact in impacts:
            positions[impact.particle] = self.center + self.radius * impact.normal

    def resolve_step(
        self, positions: Array, endpoints: Array, velocities: Array, dt: float,
        start_time: float, collect_collisions: bool = False,
    ) -> tuple[Array, Array, list[CircularWallCollision]]:
        """Resolve free-motion endpoints and velocities from the starting positions.

        Return corrected positions, velocities, and optionally collision events. Times are
        specified by the positive step length `dt` and absolute `start_time`.
        """
        positions, endpoints, velocities = _step_arrays(
            positions, endpoints, velocities, dt, start_time
        )
        self.validate_positions(positions)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            relative = (positions - self.center) / self.radius
            displacement = (endpoints - positions) / self.radius
        if not np.all(np.isfinite(relative)) or not np.all(np.isfinite(displacement)):
            raise ValueError("particle displacement is too large to resolve")

        result_positions = np.empty_like(positions)
        result_velocities = velocities.copy()
        collisions = []
        for particle, (start, delta) in enumerate(zip(relative, displacement, strict=True)):
            position = start.copy()
            distance = np.hypot(*position)
            if distance > 1.0:
                position /= distance
            remaining = np.hypot(*delta)
            if not np.isfinite(remaining):
                raise ValueError("particle displacement is too large to resolve")
            if remaining == 0:
                result_positions[particle] = self.center + self.radius * position
                continue
            direction = delta / remaining
            total = remaining
            count = 0
            while remaining > 0:
                radial = np.hypot(*position)
                projection = float(np.dot(position, direction))
                gap = max(0.0, (1.0 - radial) * (1.0 + radial))
                root = np.sqrt(projection * projection + gap)
                if projection > 0:
                    distance_to_wall = gap / (root + projection)
                else:
                    distance_to_wall = root - projection
                if distance_to_wall > remaining:
                    position += remaining * direction
                    break
                if distance_to_wall == 0 and projection == 0:
                    raise ValueError("tangential motion starting on a circular wall is undefined")
                if count >= 100_000:
                    raise ValueError("too many circular wall collisions in one step")
                if distance_to_wall > 0 and remaining - distance_to_wall == remaining:
                    raise ValueError("circular collision distance is too small to resolve")
                remaining = max(0.0, remaining - distance_to_wall)
                position += distance_to_wall * direction
                normal = position / np.hypot(*position)
                position = normal.copy()
                normal_component = float(np.dot(direction, normal))
                if collect_collisions:
                    with np.errstate(over="ignore", invalid="ignore"):
                        speed = abs(normal_component) * (total * self.radius / dt)
                    if not np.isfinite(speed):
                        raise ValueError("wall collision speed is too large")
                    impact = self.center + self.radius * position
                    collisions.append(CircularWallCollision(
                        time=float(start_time + (1.0 - remaining / total) * dt),
                        particle=particle,
                        position=(float(impact[0]), float(impact[1])),
                        normal=(float(normal[0]), float(normal[1])),
                        speed=float(speed),
                    ))
                direction -= 2.0 * normal_component * normal
                direction /= np.hypot(*direction)
                velocity = result_velocities[particle]
                result_velocities[particle] = velocity - 2.0 * np.dot(velocity, normal) * normal
                count += 1
            result_positions[particle] = self.center + self.radius * position
        collisions.sort(key=lambda event: (event.time, event.particle))
        return result_positions, result_velocities, collisions
