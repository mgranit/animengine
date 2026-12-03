import imageio_ffmpeg
import numpy as np
import pytest

from animengine import (
    CircularWalls,
    Cube,
    OrthographicCamera,
    Points,
    Scene,
    render_frame,
    render_video,
)

pytestmark = [pytest.mark.gl, pytest.mark.usefixtures("require_gl")]


def test_background_fills_frame():
    frame = render_frame(Scene(size=(64, 48), background="#ff0000"))
    assert frame.shape == (48, 64, 3)
    assert frame.dtype == np.uint8
    assert np.all(frame == [255, 0, 0])


def test_fixed_orthographic_camera_fits_viewport_with_bar_color():
    scene = Scene(
        size=(80, 40),
        background="#00ff00",
        bar_color="#ff0000",
        camera=OrthographicCamera(width=2.0, height=2.0),
    )
    frame = render_frame(scene, samples=0)
    assert np.all(frame[20, 0] == [255, 0, 0])
    assert np.all(frame[20, 20] == [0, 255, 0])


def test_fixed_orthographic_camera_defaults_bar_color_to_background():
    scene = Scene(
        size=(80, 40),
        background="#123456",
        camera=OrthographicCamera(width=2.0, height=2.0),
    )
    frame = render_frame(scene, samples=0)
    assert np.all(frame == [0x12, 0x34, 0x56])


def test_cube_is_drawn_at_screen_center():
    scene = Scene(size=(64, 64))
    scene.add(Cube())
    assert np.all(render_frame(scene)[32, 32] == 255)


def test_circular_walls_fill_outside_circle_but_not_outside_bounds():
    scene = Scene(size=(160, 160), camera=OrthographicCamera(width=4, height=4))
    scene.add(CircularWalls(0.5, (-1, -1), (1, 1), center=(0.2, 0), color="#ffffff"))
    frame = render_frame(scene, samples=0)
    assert np.all(frame[80, 88] == [0, 0, 0])
    for row, col in [(45, 80), (115, 80), (80, 45), (80, 115), (45, 45)]:
        assert np.all(frame[row, col] == [255, 255, 255])
    for row, col in [(20, 80), (140, 80), (80, 20), (80, 140)]:
        assert np.all(frame[row, col] == [0, 0, 0])


@pytest.mark.parametrize(("radius", "center"), [
    (0.8, (0.8, 0.5)),
    (0.5, (2.0, 0.0)),
    (3.0, (0.0, 0.0)),
])
def test_circular_walls_clip_for_offcenter_and_oversized_circles(radius, center):
    scene = Scene(size=(160, 160), camera=OrthographicCamera(width=4, height=4))
    scene.add(CircularWalls(radius, (-1, -1), (1, 1), center=center))
    frame = render_frame(scene, samples=0)
    x = (np.arange(160) + 0.5) / 40 - 2
    y = 2 - (np.arange(160) + 0.5) / 40
    xx, yy = np.meshgrid(x, y)
    distance = np.hypot(xx - center[0], yy - center[1])
    away_from_edges = (np.abs(np.abs(xx) - 1) > 0.03) & (np.abs(np.abs(yy) - 1) > 0.03)
    away_from_circle = np.abs(distance - radius) > 0.03
    expected = (np.abs(xx) < 1) & (np.abs(yy) < 1) & (distance > radius)
    mask = away_from_edges & away_from_circle
    np.testing.assert_array_equal(frame[:, :, 0][mask] > 0, expected[mask])


def test_image_is_top_down():
    scene = Scene(size=(64, 64), camera=OrthographicCamera(height=2.0))
    scene.add(Points([[0.0, 0.8, 0.0]], size=9.0))
    frame = render_frame(scene, samples=0)
    assert frame[:16].max() == 255
    assert frame[48:].max() == 0


def test_rendering_is_deterministic():
    scene = Scene(size=(64, 64))
    scene.add(Cube(wireframe=True))
    assert np.array_equal(render_frame(scene), render_frame(scene))


def test_render_video_calls_update_with_fixed_steps_and_writes_frames(tmp_path):
    scene = Scene(size=(64, 48))
    calls = []
    out = tmp_path / "out.mp4"

    render_video(scene, lambda t, dt: calls.append((t, dt)), duration=0.5, fps=10, out=out,
                 steps_per_frame=2, progress=False)

    assert calls[0] == (0.0, 0.0)
    assert len(calls) == 1 + 2 * 4
    assert calls[-1][0] == pytest.approx(0.4)
    assert all(dt == pytest.approx(0.05) for _, dt in calls[1:])
    assert imageio_ffmpeg.count_frames_and_secs(str(out))[0] == 5
