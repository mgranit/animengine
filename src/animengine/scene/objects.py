import numpy as np

from animengine.render import (
    DEFAULT_LINE_WIDTH,
    DEFAULT_POINT_SIZE,
    DrawMode,
    Material,
    Mesh,
    primitives,
    to_rgba,
)

from .node import Node


class Cube(Node):
    def __init__(self, position=None, size: float = 1.0, color="#ffffff",
                 wireframe: bool = False, **kwargs) -> None:
        mesh = primitives.unit_cube_edges() if wireframe else primitives.unit_cube()
        super().__init__(mesh, Material(color=color), position=position, scale=size, **kwargs)


class Axes(Node):
    """RGB axes for x, y, z."""

    def __init__(self, length: float = 1.0, position=None,
                 line_width: float = DEFAULT_LINE_WIDTH,
                 **kwargs) -> None:
        material = Material(kind="vertex_color", line_width=line_width)
        super().__init__(primitives.unit_axes(), material, position=position, scale=length,
                         **kwargs)


class Grid(Node):
    """Grid on the XY plane."""

    def __init__(self, size: float = 10.0, step: float = 1.0, color="#808080", **kwargs) -> None:
        super().__init__(primitives.make_grid(size, step), Material(color=color), **kwargs)


class RectangularWalls(Node):
    """Filled XY area inside outer bounds and outside an inner rectangle, in local coordinates."""

    def __init__(self, lower, upper, outer_lower, outer_upper, color="#ffffff",
                 **kwargs) -> None:
        bounds = np.asarray((lower, upper, outer_lower, outer_upper), dtype=np.float64)
        if bounds.shape != (4, 2) or not np.all(np.isfinite(bounds)):
            raise ValueError("rectangle corners must be finite 2D coordinates")
        lower, upper, outer_lower, outer_upper = bounds
        if np.any(upper <= lower) or np.any(outer_upper <= outer_lower):
            raise ValueError("each rectangle's upper corner must exceed its lower corner")

        lower = np.clip(lower, outer_lower, outer_upper)
        upper = np.clip(upper, outer_lower, outer_upper)
        rectangles = (
            (outer_lower[0], outer_lower[1], outer_upper[0], lower[1]),
            (outer_lower[0], upper[1], outer_upper[0], outer_upper[1]),
            (outer_lower[0], lower[1], lower[0], upper[1]),
            (upper[0], lower[1], outer_upper[0], upper[1]),
        )
        vertices = []
        for left, bottom, right, top in rectangles:
            vertices.extend([
                (left, bottom), (right, bottom), (right, top),
                (left, bottom), (right, top), (left, top),
            ])
        super().__init__(Mesh(np.array(vertices)), Material(color=color), **kwargs)


def _clip_polygon_to_rectangle(vertices, lower, upper):
    for axis, limit, keep_greater in (
        (0, lower[0], True), (0, upper[0], False),
        (1, lower[1], True), (1, upper[1], False),
    ):
        if not vertices:
            break
        clipped = []
        previous = vertices[-1]
        previous_inside = previous[axis] >= limit if keep_greater else previous[axis] <= limit
        for current in vertices:
            current_inside = current[axis] >= limit if keep_greater else current[axis] <= limit
            if current_inside != previous_inside:
                fraction = (limit - previous[axis]) / (current[axis] - previous[axis])
                clipped.append(previous + fraction * (current - previous))
            if current_inside:
                clipped.append(current)
            previous, previous_inside = current, current_inside
        vertices = clipped
    return vertices


class CircularWalls(Node):
    """Filled XY area outside a polygonal circle and inside outer bounds.

    Coordinates are local to the node. The fixed geometry approximates the circle with
    `segments` edges; it does not track a physics boundary or camera automatically.
    """

    def __init__(
        self, radius: float, outer_lower, outer_upper, *, center=(0.0, 0.0),
        segments: int = 128, color="#ffffff", **kwargs,
    ) -> None:
        bounds = np.asarray((center, outer_lower, outer_upper), dtype=np.float64)
        if bounds.shape != (3, 2) or not np.all(np.isfinite(bounds)):
            raise ValueError("circle center and outer corners must be finite 2D coordinates")
        center, outer_lower, outer_upper = bounds
        radius = float(radius)
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("circle radius must be finite and positive")
        if np.any(outer_upper <= outer_lower):
            raise ValueError("outer upper corner must exceed outer lower corner")
        if not isinstance(segments, int) or isinstance(segments, bool) or segments < 3:
            raise ValueError("segments must be an integer of at least 3")

        corners = np.array([
            outer_lower, (outer_lower[0], outer_upper[1]),
            outer_upper, (outer_upper[0], outer_lower[1]),
        ])
        with np.errstate(over="ignore", invalid="ignore"):
            offsets = corners - center
            max_distance = np.max(np.hypot(offsets[:, 0], offsets[:, 1]))
            outer_radius = max(radius, max_distance) / np.cos(np.pi / segments)
        if not np.isfinite(outer_radius):
            raise ValueError("circle or outer bounds are too large")
        angles = np.arange(segments) * (2 * np.pi / segments)
        directions = np.column_stack((np.cos(angles), np.sin(angles)))
        inner = center + radius * directions
        outer = center + outer_radius * directions
        if not np.all(np.isfinite(inner)) or not np.all(np.isfinite(outer)):
            raise ValueError("circle or outer bounds are too large")

        vertices = []
        for i in range(segments):
            j = (i + 1) % segments
            for triangle in ((inner[i], outer[i], outer[j]), (inner[i], outer[j], inner[j])):
                polygon = _clip_polygon_to_rectangle(list(triangle), outer_lower, outer_upper)
                for k in range(1, len(polygon) - 1):
                    vertices.extend((polygon[0], polygon[k], polygon[k + 1]))
        super().__init__(
            Mesh(np.asarray(vertices, dtype=np.float64).reshape(-1, 2)),
            Material(color=to_rgba(color)),
            **kwargs,
        )


class Lines(Node):
    """Line segments (consecutive point pairs), or a connected strip with `strip=True`."""

    def __init__(self, points=None, color="#ffffff", width: float = DEFAULT_LINE_WIDTH,
                 strip: bool = False, **kwargs) -> None:
        mode = DrawMode.LINE_STRIP if strip else DrawMode.LINES
        mesh = Mesh(np.zeros((0, 3)) if points is None else points, mode=mode, dynamic=True)
        super().__init__(mesh, Material(color=color, line_width=width), **kwargs)

    def set_points(self, points) -> None:
        self.mesh.set_positions(points)


class Points(Node):
    """Round points; `size` is in pixels of the render target."""

    def __init__(self, points=None, color="#ffffff", size: float = DEFAULT_POINT_SIZE,
                 **kwargs) -> None:
        mesh = Mesh(np.zeros((0, 3)) if points is None else points, mode=DrawMode.POINTS,
                    dynamic=True)
        super().__init__(mesh, Material(kind="points", color=color, point_size=size), **kwargs)

    def set_points(self, points) -> None:
        self.mesh.set_positions(points)
