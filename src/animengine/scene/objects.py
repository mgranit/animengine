import numpy as np

from animengine.render import (
    DEFAULT_LINE_WIDTH,
    DEFAULT_POINT_SIZE,
    DrawMode,
    Material,
    Mesh,
    primitives,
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
