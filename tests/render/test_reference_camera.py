"""Test the Blender camera that reproduces the page's off-axis view.

The pinhole below follows Blender's own viewplane computation
(``BKE_camera_params_compute_viewplane``): the sensor spans the larger side,
with each side weighted by its pixel aspect, and lens shift is in units of that
side. Projecting through it must land on the pixels abyss's own projection
gives. The Cycles render of the test markers is the check that Blender agrees.
"""

import numpy as np
import pytest

from abyss.params.abyss_devices import get_screen
from abyss.render.frustum import eye_in_screen_frame
from abyss.render.frustum import project_points
from abyss.render.frustum import view_projection_matrix
from abyss.render.reference_camera import GLTF_TO_BLENDER
from abyss.render.reference_camera import blender_placement
from abyss.render.reference_camera import cycles_camera

EYES = [
    [0.0, 0.1005, 0.6],
    [0.05, -0.03, 0.55],
    [-0.12, 0.2, 0.35],
]

POINTS = np.array([[-0.1, 0.05, -0.05], [0.1, -0.04, -0.3], [0.0, 0.0, -1.2]])
"""Screen-frame points behind the panel."""


def blender_pinhole(camera: dict, points_screen: np.ndarray) -> np.ndarray:
    """Project screen-frame points through the described camera, to pixels."""
    width_px, height_px = camera["resolution"]
    aspect_x, aspect_y = camera["pixel_aspect"]
    y_correction = aspect_y / aspect_x
    horizontal = aspect_x * width_px >= aspect_y * height_px
    view_factor = width_px if horizontal else y_correction * height_px
    clip = camera["clip_start"]
    pixel = camera["sensor_width"] * clip / camera["lens"] / view_factor
    across = width_px * pixel
    up = y_correction * height_px * pixel
    eye = GLTF_TO_BLENDER.T @ np.array(camera["location"])
    rel = points_screen - eye
    at_clip = rel[:, :2] * clip / -rel[:, 2:3]
    centre_x = camera["shift_x"] * view_factor * pixel
    centre_y = camera["shift_y"] * view_factor * pixel
    x = (at_clip[:, 0] - centre_x + across / 2) / across * width_px
    y = height_px - (at_clip[:, 1] - centre_y + up / 2) / up * height_px
    return np.stack([x, y], axis=1)


@pytest.mark.parametrize("eye", EYES)
@pytest.mark.parametrize(
    ("screen", "size"), [("g7_internal", (1280, 718)), ("pixel7pro", (541, 1163))]
)
def test_pinhole_lands_on_abyss_pixels(
    eye: list[float], screen: str, size: tuple[int, int]
) -> None:
    """Landscape and portrait panels, eyes on and off axis: within 0.01 px."""
    config = get_screen(screen)
    camera = cycles_camera(config, np.array(eye), *size)
    want = project_points(view_projection_matrix(config, np.array(eye)), POINTS, *size)
    assert np.allclose(blender_pinhole(camera, POINTS), want, atol=0.01)


def test_on_axis_eye_has_no_shift() -> None:
    """An eye square to the panel centre sees a centred image."""
    screen = get_screen("g7_internal")
    eye = np.array(screen.camera_to_centre_m) + np.array([0.0, 0.0, 0.6])
    eye_screen = eye_in_screen_frame(eye, screen)
    assert np.allclose(eye_screen[:2], 0, atol=1e-12)
    camera = cycles_camera(screen, eye, 1280, 718)
    assert abs(camera["shift_x"]) < 1e-12
    assert abs(camera["shift_y"]) < 1e-12


def test_placement_maps_like_the_gltf_importer() -> None:
    """Position maps as the importer does; a glTF y turn is a Blender z turn."""
    half_turn = [0.0, np.sin(np.pi / 4), 0.0, np.cos(np.pi / 4)]
    placed = blender_placement(
        {"position": [0.1, -1.4, -3.5], "quaternion": half_turn, "scale": 2}
    )
    assert np.allclose(placed["location"], [0.1, 3.5, -1.4])
    w, x, y, z = placed["rotation_quaternion"]
    assert np.allclose([w, x, y, z], [np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])
    assert placed["scale"] == 2
