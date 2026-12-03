import numpy as np
from numpy.typing import NDArray

from .events import CircularWallCollision, WallCollision

Array = NDArray[np.float64]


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

    Folding a completed step is exact for free motion, even across multiple walls. With
    acceleration it is an approximation: the integrator does not resolve the impact time
    or integrate the remaining part of the step after impact.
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
        """Resolve unconstrained endpoints and velocities from the starting positions.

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

    Free motion is resolved along its path, including multiple impacts. With acceleration,
    the path between the integrated endpoints is approximated by a straight chord.
    Exactly tangential motion starting on the wall is undefined and raises ValueError.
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

    def resolve_step(
        self, positions: Array, endpoints: Array, velocities: Array, dt: float,
        start_time: float, collect_collisions: bool = False,
    ) -> tuple[Array, Array, list[CircularWallCollision]]:
        """Resolve unconstrained endpoints and velocities from the starting positions.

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
