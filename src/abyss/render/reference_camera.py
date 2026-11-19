"""The page's view for an eye, as a Blender camera, for a Cycles reference render.

A Cycles render of the same scene from the same eye, through the same panel, is
what a real-time frame is judged against. Blender has no off-axis projection
matrix, but a camera with lens shift is the same thing: an unrotated pinhole at
the eye whose image is the panel's rectangle. This module turns abyss's frustum
into that camera, so both renders come from one source.

The Blender script runs in its own environment and cannot import abyss, so the
camera is handed over as a plain dict, written as JSON.

Frames. The screen frame and glTF are both ``+Y`` up with the viewer at ``+Z``;
Blender is ``+Z`` up, and its glTF importer maps glTF ``(x, y, z)`` to Blender
``(x, -z, y)``. A Blender camera looks down its own ``-Z`` with ``+Y`` up, so a
quarter turn about ``X`` points it down Blender's ``+Y``, which is the screen
frame's ``-Z``, into the panel.
"""

import math

import numpy as np

from abyss.config.screen import ScreenConfig
from abyss.render.frustum import DEFAULT_FAR_M
from abyss.render.frustum import DEFAULT_NEAR_M
from abyss.render.frustum import eye_in_screen_frame
from abyss.render.frustum import frustum_for_eye

SENSOR_MM = 36.0
"""The sensor's larger side. Only the ratio of lens to sensor matters."""

GLTF_TO_BLENDER = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
"""Maps a glTF (and screen frame) vector to Blender's axes, as the importer does."""

LOOK_INTO_PANEL = (math.pi / 2, 0.0, 0.0)
"""Euler XYZ that turns a Blender camera to look down Blender ``+Y``, ``+Z`` up."""


def to_blender(vector: np.ndarray) -> list[float]:
    """Return a screen-frame or glTF vector in Blender's axes."""
    return (GLTF_TO_BLENDER @ np.asarray(vector, dtype=float)).tolist()


def quaternion_to_blender(quaternion_xyzw: list[float]) -> list[float]:
    """Return a glTF rotation in Blender's axes, as Blender's ``w, x, y, z``.

    Rotating in glTF axes and then mapping to Blender's is mapping first and
    rotating about the mapped axis, so the vector part maps as a vector does.
    """
    x, y, z, w = quaternion_xyzw
    bx, by, bz = to_blender(np.array([x, y, z]))
    return [w, bx, by, bz]


def cycles_camera(
    screen: ScreenConfig,
    eye_camera_m: np.ndarray,
    width_px: int,
    height_px: int,
    near_m: float = DEFAULT_NEAR_M,
    far_m: float = DEFAULT_FAR_M,
) -> dict:
    """Describe the Blender camera that sees what the page sees for an eye.

    Blender's ``AUTO`` sensor fit spans the image's larger side, and lens shift
    is in units of that side, so both follow from the frustum's extent at the
    near plane. An output size is rarely exactly the panel's aspect; the page
    stretches the frustum over it, and Blender does the same through a pixel
    aspect (at least 1 on each axis, as Blender requires).

    Args:
        screen: The panel.
        eye_camera_m: The eye in the tracking camera's frame, metres.
        width_px: Output width.
        height_px: Output height; the aspect should be the panel's.
        near_m: Near clip plane.
        far_m: Far clip plane.

    Returns:
        ``location`` and ``rotation_euler`` in Blender's axes, ``lens`` and
        ``sensor_width`` in mm, ``sensor_fit``, ``shift_x``, ``shift_y``,
        ``clip_start``, ``clip_end``, ``resolution`` and ``pixel_aspect``.
    """
    frustum = frustum_for_eye(screen, eye_camera_m, near_m, far_m)
    width = frustum.right - frustum.left
    height = frustum.top - frustum.bottom
    larger = max(width, height)
    x_over_y = (width / height) * height_px / width_px
    pixel_aspect = [x_over_y, 1.0] if x_over_y >= 1 else [1.0, 1 / x_over_y]
    eye = eye_in_screen_frame(eye_camera_m, screen)
    return {
        "location": to_blender(eye),
        "rotation_euler": list(LOOK_INTO_PANEL),
        "lens": SENSOR_MM * frustum.near / larger,
        "sensor_width": SENSOR_MM,
        "sensor_fit": "AUTO",
        "shift_x": (frustum.right + frustum.left) / 2 / larger,
        "shift_y": (frustum.top + frustum.bottom) / 2 / larger,
        "clip_start": frustum.near,
        "clip_end": frustum.far,
        "resolution": [width_px, height_px],
        "pixel_aspect": pixel_aspect,
    }


def blender_placement(placement: dict) -> dict:
    """Return a model's placement file in Blender's axes.

    Args:
        placement: ``position``, ``quaternion`` (x, y, z, w) and ``scale``, in
            the screen frame, as the page reads them.

    Returns:
        ``location``, ``rotation_quaternion`` (w, x, y, z) and ``scale``.
    """
    return {
        "location": to_blender(np.array(placement["position"])),
        "rotation_quaternion": quaternion_to_blender(placement["quaternion"]),
        "scale": placement["scale"],
    }
