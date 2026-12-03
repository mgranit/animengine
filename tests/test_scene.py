import numpy as np
import pytest

from animengine import (
    CircularWalls,
    Cube,
    Lines,
    Node,
    PerspectiveCamera,
    Points,
    RectangularWalls,
    Scene,
)
from animengine.linalg import Frame
from animengine.render import to_rgba


def test_child_inherits_parent_transform():
    parent = Node(position=(1, 0, 0))
    child = parent.add(Cube(position=(0, 2, 0)))
    (item,) = list(parent.draw_items())
    assert item.mesh is child.mesh
    assert np.allclose(item.model[:3, 3], [1, 2, 0])


def test_node_pose_is_a_frame_and_position_rotation_are_views():
    node = Node(position=(1, 2, 3), rotation=(10, 20, 30))
    assert isinstance(node.frame, Frame)
    assert np.allclose(node.frame.origin, [1, 2, 3])
    assert np.allclose(node.rotation, [10, 20, 30])
    node.position = (4, 5, 6)
    node.rotation = (0, 0, 90)
    assert np.allclose(node.frame.origin, [4, 5, 6])
    assert np.allclose(node.frame.x_axis, [0, 1, 0])
    with pytest.raises(ValueError):
        node.position[0] = 1.0


def test_node_local_matrix_is_frame_times_scale():
    node = Node(position=(1, 2, 3), rotation=(10, 20, 30), scale=(1, 2, 3))
    expected = node.frame.matrix() @ np.diag([1.0, 2.0, 3.0, 1.0])
    assert np.allclose(node.local_matrix, expected)


def test_node_accepts_frame_but_not_frame_and_position():
    frame = Frame.from_euler((0, 0, 90), origin=(1, 0, 0))
    assert Cube(frame=frame).frame is frame
    with pytest.raises(ValueError):
        Node(frame=frame, position=(0, 0, 0))


def test_parent_links_and_reparenting_rules():
    parent, child = Node(), Node()
    parent.add(child)
    assert child.parent is parent
    with pytest.raises(ValueError):
        Node().add(child)
    with pytest.raises(ValueError):
        child.add(parent)
    with pytest.raises(ValueError):
        parent.add(parent)
    parent.remove(child)
    assert child.parent is None


def test_world_frame_composes_parent_chain_and_matches_draw_matrix():
    root = Node(frame=Frame.from_euler((0, 0, 90), origin=(1, 0, 0)))
    child = root.add(Cube(position=(0, 2, 0), rotation=(0, 0, 90)))
    (item,) = list(root.draw_items())
    world = child.world_frame
    assert np.allclose(world.origin, [-1, 0, 0])
    assert np.allclose(world.x_axis, [-1, 0, 0])
    assert np.allclose(world.matrix(), child.world_matrix)
    assert np.allclose(item.model, child.world_matrix)


def test_world_frame_ignores_uniform_scale_of_ancestors():
    parent = Node(position=(1, 0, 0), scale=2.0)
    child = parent.add(Node(position=(1, 0, 0)))
    world = child.world_frame
    assert np.allclose(world.origin, [3, 0, 0])
    assert np.allclose(world.basis, np.eye(3))


def test_camera_mounted_on_node_follows_it():
    bob = Node(position=(0, 0, 0))
    camera = PerspectiveCamera(position=(0, 0, 0), target=(0, 1, 0))
    camera.parent = bob
    before = camera.view_matrix
    bob.position = (5, 0, 0)
    assert not np.allclose(camera.view_matrix, before)
    assert np.allclose(camera.world_frame.origin, [5, 0, 0])
    ndc = camera.projection_matrix(1.0) @ camera.view_matrix @ [5, 1, 0, 1]
    assert np.allclose(ndc[:2] / ndc[3], [0, 0], atol=1e-6)


def test_invisible_nodes_are_not_drawn():
    scene = Scene()
    cube = scene.add(Cube())
    cube.visible = False
    assert list(scene.root.draw_items()) == []


def test_scale_accepts_scalar_and_vector():
    node = Node()
    node.scale = 2.0
    assert np.array_equal(node.scale, [2, 2, 2])
    node.scale = (1, 2, 3)
    assert np.array_equal(node.scale, [1, 2, 3])


def test_cubes_share_one_mesh():
    assert Cube().mesh is Cube().mesh


def test_rectangular_walls_follow_inner_and_outer_bounds():
    walls = RectangularWalls((-0.5, -0.25), (1.0, 0.75), (-2.0, -1.0), (2.0, 1.0),
                             position=(1, 2, 0))
    assert walls.mesh is not None
    rectangles = walls.mesh.positions.reshape(4, 6, 2)
    bounds = [(vertices.min(axis=0), vertices.max(axis=0)) for vertices in rectangles]
    for (lower, upper), (expected_lower, expected_upper) in zip(
        bounds,
        [
            ((-2.0, -1.0), (2.0, -0.25)),
            ((-2.0, 0.75), (2.0, 1.0)),
            ((-2.0, -0.25), (-0.5, 0.75)),
            ((1.0, -0.25), (2.0, 0.75)),
        ],
        strict=True,
    ):
        np.testing.assert_allclose(lower, expected_lower)
        np.testing.assert_allclose(upper, expected_upper)
    (item,) = list(walls.draw_items())
    np.testing.assert_allclose(item.model[:3, 3], [1, 2, 0])


@pytest.mark.parametrize(
    ("lower", "upper", "wall_area"),
    [
        ((-3.0, -2.0), (3.0, 2.0), 0.0),
        ((3.0, -0.25), (4.0, 0.25), 8.0),
        ((-1.0, -0.5), (3.0, 0.5), 5.0),
    ],
)
def test_rectangular_walls_are_clipped_to_outer_bounds(lower, upper, wall_area):
    walls = RectangularWalls(lower, upper, (-2.0, -1.0), (2.0, 1.0))
    assert walls.mesh is not None
    triangles = walls.mesh.positions.reshape(-1, 3, 2)
    a = triangles[:, 1] - triangles[:, 0]
    b = triangles[:, 2] - triangles[:, 0]
    area = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / 2
    assert area == pytest.approx(wall_area)


@pytest.mark.parametrize(
    ("lower", "upper", "outer_lower", "outer_upper"),
    [
        ((0, 0), (0, 1), (-2, -1), (2, 1)),
        ((0, 0), (1, 1), (2, 0), (1, 1)),
        ((0, np.nan), (1, 1), (-2, -1), (2, 1)),
        ((0, 0, 0), (1, 1, 1), (-2, -1, 0), (2, 1, 0)),
    ],
)
def test_rectangular_walls_reject_invalid_bounds(lower, upper, outer_lower, outer_upper):
    with pytest.raises(ValueError):
        RectangularWalls(lower, upper, outer_lower, outer_upper)


def test_circular_walls_geometry_is_clipped_and_uses_node_transform():
    walls = CircularWalls(0.5, (-1, -1), (1, 1), center=(0.2, 0.1),
                          segments=64, position=(1, 2, 0))
    assert walls.mesh is not None
    vertices = walls.mesh.positions
    assert np.all(vertices >= -1.000001)
    assert np.all(vertices <= 1.000001)
    assert np.all(np.linalg.norm(vertices - [0.2, 0.1], axis=1) >= 0.5 * np.cos(np.pi / 64) - 1e-6)
    (item,) = list(walls.draw_items())
    np.testing.assert_allclose(item.model[:3, 3], [1, 2, 0])


@pytest.mark.parametrize(("radius", "center", "expected_area"), [
    (0.25, (4, 0), 4.0),
    (3.0, (0, 0), 0.0),
])
def test_circular_walls_cover_or_exclude_outer_rectangle(radius, center, expected_area):
    walls = CircularWalls(radius, (-1, -1), (1, 1), center=center)
    assert walls.mesh is not None
    triangles = walls.mesh.positions.reshape(-1, 3, 2)
    a = triangles[:, 1] - triangles[:, 0]
    b = triangles[:, 2] - triangles[:, 0]
    area = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / 2
    assert area == pytest.approx(expected_area, abs=1e-5)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"radius": 0},
        {"radius": np.inf},
        {"center": (np.nan, 0)},
        {"outer_upper": (-2, 1)},
        {"segments": 2},
        {"segments": 3.5},
    ],
)
def test_circular_walls_reject_invalid_geometry(kwargs):
    args = {"radius": 1, "outer_lower": (-1, -1), "outer_upper": (1, 1)}
    args.update(kwargs)
    with pytest.raises(ValueError):
        CircularWalls(**args)


def test_set_points_bumps_only_the_positions_version():
    points = Points()
    seen = {"positions": points.mesh.version("positions")}
    assert points.mesh.changed_since(seen) == []
    points.set_points([[0, 0], [1, 1]])
    assert points.mesh.changed_since(seen) == ["positions"]
    assert points.mesh.positions.dtype == np.float32


def test_mesh_attribute_setters_track_indices():
    mesh = Lines().mesh
    seen = {"positions": mesh.version("positions")}
    mesh.set_indices([0, 1])

    assert mesh.changed_since(seen) == ["indices"]
    assert mesh.indices.dtype == np.uint32
    assert mesh.indices.shape == (2,)


def test_mesh_rejects_bad_shapes():
    with pytest.raises(ValueError):
        Lines().set_points(np.zeros((4, 5)))


def test_to_rgba():
    assert np.allclose(to_rgba("#ff0000"), [1, 0, 0, 1])
    assert np.allclose(to_rgba("#f008"), [1, 0, 0, 0x88 / 255])
    assert np.allclose(to_rgba((0.1, 0.2, 0.3)), [0.1, 0.2, 0.3, 1.0])
    with pytest.raises(ValueError):
        to_rgba("red")
