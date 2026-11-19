"""A glTF model in the page, drawn by three.js, held to the Python projection.

The synthetic model's markers are projected with Python and each one's colour
is looked for at that pixel in the frame read back from the canvas. The colour
looked for is the one :mod:`abyss.ui.tonemap` predicts through the page's AgX
and sRGB output, so the check covers the colour pipeline as well as the
geometry: a lost tone mapping or a second sRGB encoding finds no marker, and
nor does a texture that failed to load, since one marker's colour is only in
its embedded image.
"""

import base64

import cv2 as cv
import numpy as np
from playwright.sync_api import Browser
import pytest

from abyss.params.abyss_devices import get_screen
from abyss.render.frustum import project_points
from abyss.render.frustum import view_projection_matrix
from abyss.ui.browser import open_page
from abyss.ui.browser import wait_until
from abyss.ui.model import LIGHT_MAP_MODEL_NAME
from abyss.ui.model import LIGHT_MAP_QUAD_M
from abyss.ui.model import TEST_MODEL_NAME
from abyss.ui.model import TEST_MODEL_POINTS
from abyss.ui.model import drawn_colours_linear
from abyss.ui.model import light_map_drawn_linear
from abyss.ui.tonemap import lit_to_bgr8

OUTPUT = (1280, 718)
"""Close to g7_internal's aspect, as in the scene tests."""

EYES = [
    [0.0, 0.1005, 0.6],
    [0.05, -0.03, 0.55],
    [-0.12, 0.2, 0.35],
]
"""Camera-frame eyes: on axis, off to one side, close and off to the other."""

SEARCH_PX = 40
"""How far from the projected point a marker's pixels are looked for."""

TOLERANCE_PX = 2.0
"""How far the drawn marker's centre may sit from the projected point."""

COLOUR_TOLERANCE = 4
"""Largest channel difference from the predicted colour, out of 255: GPU rounding."""

MIN_PIXELS = 20
"""Fewer matching pixels than this is no marker."""

MODEL_TIMEOUT_MS = 60_000


def render_model(
    browser: Browser, base_url: str, eye: list[float], name: str = TEST_MODEL_NAME
) -> np.ndarray:
    """Draw a test model for an eye and read the frame back.

    Args:
        browser: The browser.
        base_url: The server.
        eye: Camera-frame eye, metres.
        name: The test model.

    Returns:
        The frame, BGR, at :data:`OUTPUT` size.
    """
    eye_text = ",".join(str(v) for v in eye)
    url = f"{base_url}/phone_web/?screen=g7_internal&eye={eye_text}"
    url += f"&size={OUTPUT[0]}x{OUTPUT[1]}&model={name}"
    page, log = open_page(browser, url)
    wait_until(
        page, "['done', 'error'].includes(window.abyss.status)", MODEL_TIMEOUT_MS
    )
    assert page.evaluate("window.abyss.status") == "done", page.evaluate(
        "window.abyss.error"
    )
    model = page.evaluate("window.abyss.model")
    data_url = page.evaluate("document.getElementById('scene').toDataURL('image/png')")
    page.context.close()
    assert not log.errors, log.errors
    # A texture that fails to load is a console error, not a page error.
    assert not [line for line in log.console if line.startswith("error")], log.console
    if name == TEST_MODEL_NAME:
        assert model["meshes"] == len(TEST_MODEL_POINTS)
        assert model["triangles"] == 8 * len(TEST_MODEL_POINTS)
    png = base64.b64decode(data_url.split(",", 1)[1])
    frame = cv.imdecode(np.frombuffer(png, np.uint8), cv.IMREAD_COLOR)
    assert frame is not None
    assert frame.shape[:2] == (OUTPUT[1], OUTPUT[0])
    return frame


def marker_centre(
    frame: np.ndarray, want_bgr: np.ndarray, near: np.ndarray
) -> np.ndarray:
    """Return the centroid of the predicted colour's pixels near a point, ``(x, y)``."""
    x, y = (round(v) for v in near)
    rows = slice(max(0, y - SEARCH_PX), y + SEARCH_PX + 1)
    cols = slice(max(0, x - SEARCH_PX), x + SEARCH_PX + 1)
    window = frame[rows, cols].astype(int)
    match = np.abs(window - want_bgr).max(axis=2) <= COLOUR_TOLERANCE
    found_rows, found_cols = np.nonzero(match)
    assert len(found_rows) >= MIN_PIXELS, (
        f"no marker of {want_bgr.tolist()} near {near.tolist()}; "
        f"the pixel there is {frame[y, x].tolist()}"
    )
    return np.array([found_cols.mean() + cols.start, found_rows.mean() + rows.start])


@pytest.mark.parametrize("eye", EYES)
def test_markers_land_where_python_projects_them_in_the_predicted_colour(
    browser: Browser, base_url: str, eye: list[float]
) -> None:
    """Every marker is centred on its Python-projected pixel, in its AgX colour."""
    frame = render_model(browser, base_url, eye)
    matrix = view_projection_matrix(get_screen("g7_internal"), np.array(eye))
    want = project_points(matrix, TEST_MODEL_POINTS, *OUTPUT)
    for colour, pixel in zip(lit_to_bgr8(drawn_colours_linear()), want, strict=True):
        got = marker_centre(frame, colour, pixel)
        assert np.linalg.norm(got - pixel) <= TOLERANCE_PX, (
            colour.tolist(),
            got,
            pixel,
        )


LIGHT_MAP_WINDOW_PX = 5
"""Half-width of the patch read at the quad's centre."""


def test_light_map_lights_the_quad_and_the_environment_adds_no_diffuse(
    browser: Browser, base_url: str
) -> None:
    """The quad shows the light map's irradiance times albedo over pi, and no more.

    The page lights a model by its environment as well, and three adds the
    environment's diffuse light to a light map's. A light map already holds the
    scene's indirect light, so the page drops the environment's diffuse term
    where there is one; the quad has no specular, so its colour is the light
    map's alone. Counted twice, it comes out brighter.
    """
    eye = [0.0, 0.1005, 0.6]
    frame = render_model(browser, base_url, eye, LIGHT_MAP_MODEL_NAME)
    matrix = view_projection_matrix(get_screen("g7_internal"), np.array(eye))
    centre = np.array([LIGHT_MAP_QUAD_M[:3]])
    x, y = (round(v) for v in project_points(matrix, centre, *OUTPUT)[0])
    w = LIGHT_MAP_WINDOW_PX
    patch = frame[y - w : y + w + 1, x - w : x + w + 1].reshape(-1, 3)
    got = np.median(patch, axis=0)
    want = lit_to_bgr8(light_map_drawn_linear())
    assert np.abs(got - want).max() <= COLOUR_TOLERANCE, (got, want)
