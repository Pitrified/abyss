"""Render a model's view in the page and in Cycles, and put the two side by side.

    uv run --no-sync python scripts/compare_reference.py test_objects
    uv run --no-sync python scripts/compare_reference.py test_markers --markers

Both renders come from one source: abyss computes the camera for an eye
(:func:`abyss.render.reference_camera.cycles_camera`) and the model's placement
in Blender's axes, writes them as JSON, and the Blender script in its own
environment renders that view. The page's frame is drawn on g7's GPU by headless
Chromium at the same size, so the pixel grids match.

Written to ``build/reference/``: ``<name>_page.png``, ``<name>_cycles.png``
(transparent where Cycles drew nothing) and ``<name>_compare.png``, the page, the
reference over the page's background, and their difference four times
brightened. The mean difference over the model's pixels is printed per channel.

``--blend`` renders the reference from ``<name>.blend`` beside the model, the
scene before any bake with its own lamps and procedural materials, instead of
importing the GLB: that is the reference for baked light. The comparison is
then also made region by region, by mean colour over a grid of cells the model
covers, which is what shows a light map scaled wrong or light counted twice.

``--linear`` turns tone mapping off on both sides (the page's ``tonemap=off``,
Blender's ``Standard`` view), so the comparison measures light alone: Blender's
AgX and three.js's are separate implementations, and on the room they differ
by about 15% in luminance, with three's a little cooler.

``--markers`` checks the camera instead of the look: for the test markers GLB
(``abyss.ui.model``), each marker's centroid in the Cycles frame is compared with
the pixel Python projects it to. That is what shows the lens shift and the axis
mapping are right.

Not a test: it needs the GPU, bpy's environment and tens of seconds.
"""

import argparse
import base64
from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess

import cv2 as cv
from loguru import logger as lg
import numpy as np

from abyss.params.abyss_devices import get_screen
from abyss.params.abyss_params import get_abyss_paths
from abyss.render.frustum import project_points
from abyss.render.frustum import view_projection_matrix
from abyss.render.reference_camera import blender_placement
from abyss.render.reference_camera import cycles_camera
from abyss.ui.browser import launch_chromium
from abyss.ui.browser import open_page
from abyss.ui.browser import wait_until
from abyss.ui.model import TEST_MODEL_NAME
from abyss.ui.model import TEST_MODEL_POINTS
from abyss.ui.model import write_test_model
from abyss.ui.page_config import scene_document
from abyss.ui.serve import ServeConfig
from abyss.ui.serve import running_server

BLENDER_SCRIPT = Path(__file__).parent / "blender" / "build_assets.py"
PAGE_TIMEOUT_MS = 120_000
COVERED = 250
"""Alpha at or above this is a pixel the model fully covers in the reference."""
DIFF_GAIN = 4
SEARCH_PX = 40


def write_view(name: str, models: Path, args: argparse.Namespace, out: Path) -> Path:
    """Write the view JSON the Blender script renders."""
    placement = json.loads((models / f"{name}.json").read_text())
    environment = placement.get("environment")
    model = models / placement["file"]
    if args.blend:
        model = model.with_suffix(".blend")
        environment = None
    view = {
        "camera": cycles_camera(
            get_screen(args.screen), np.array(args.eye), *args.size
        ),
        "placement": blender_placement(placement),
        "model": str(model),
        "environment": str(models / environment) if environment else None,
        "view_transform": "Standard" if args.linear else "AgX",
    }
    path = out / f"{name}_view.json"
    path.write_text(json.dumps(view, indent=1) + "\n")
    return path


class UvNotFoundError(FileNotFoundError):
    """Raised when ``uv``, which runs the Blender script, is not on the PATH."""

    def __init__(self) -> None:
        """Say what is missing and what it is for."""
        super().__init__("uv is not on the PATH; it runs scripts/blender/ in bpy's env")


class UnreadableImageError(OSError):
    """Raised when a render that should have been written cannot be read."""

    def __init__(self, path: Path) -> None:
        """Name the file."""
        super().__init__(f"cannot read the image {path}")


def read_image(path: Path, flags: int = cv.IMREAD_COLOR) -> np.ndarray:
    """Read a PNG, raising rather than returning None."""
    image = cv.imread(str(path), flags)
    if image is None:
        raise UnreadableImageError(path)
    return image


def render_cycles(view: Path, png: Path, samples: int) -> None:
    """Run the Blender script's ``reference`` command in its own environment."""
    uv = shutil.which("uv")
    if uv is None:
        raise UvNotFoundError
    command = [uv, "run", "--script", BLENDER_SCRIPT, "reference", view, png]
    subprocess.run([*map(str, command), "--samples", str(samples)], check=True)  # noqa: S603 - our own paths and numbers, no shell


def render_page(name: str, models: Path, args: argparse.Namespace, png: Path) -> None:
    """Draw the model's fixed-eye frame on the GPU and save the canvas."""
    eye = ",".join(str(v) for v in args.eye)
    query = f"screen={args.screen}&eye={eye}&size={args.size[0]}x{args.size[1]}"
    if args.linear:
        query += "&tonemap=off"
    config = replace(ServeConfig.default(), models_dir=models)
    with running_server(config) as base, launch_chromium(None, gpu=True) as browser:
        page, log = open_page(browser, f"{base}/phone_web/?{query}&model={name}")
        wait_until(
            page, "['done', 'error'].includes(window.abyss.status)", PAGE_TIMEOUT_MS
        )
        error = page.evaluate("window.abyss.error")
        data = page.evaluate("document.getElementById('scene').toDataURL('image/png')")
        page.context.close()
    if error or log.errors:
        lg.error(f"page: {error} {log.errors}")
    png.write_bytes(base64.b64decode(data.split(",", 1)[1]))


def compare(name: str, args: argparse.Namespace, out: Path) -> None:
    """Composite the reference over the page's background and measure the difference."""
    page = read_image(out / f"{name}_page.png")
    cycles = read_image(out / f"{name}_cycles.png", cv.IMREAD_UNCHANGED)
    background = np.array(scene_document(args.screen)["background"], dtype=float)
    alpha = cycles[..., 3:4].astype(float) / 255
    over = cycles[..., :3].astype(float) * alpha + background * (1 - alpha)
    over = np.round(over).astype(np.uint8)
    diff = np.abs(page.astype(int) - over.astype(int))
    covered = cycles[..., 3] >= COVERED
    mean = diff[covered].mean(axis=0) if covered.any() else np.zeros(3)
    lg.info(
        f"{name}: {covered.sum()} model pixels, mean difference "
        f"B {mean[0]:.1f} G {mean[1]:.1f} R {mean[2]:.1f} of 255"
    )
    shown = np.clip(diff * DIFF_GAIN, 0, 255).astype(np.uint8)
    cv.imwrite(str(out / f"{name}_compare.png"), np.hstack([page, over, shown]))
    if args.blend:
        compare_regions(page, over, covered)


GRID = (6, 12)
"""Columns and rows of the region comparison, on a portrait panel."""

MIN_COVERED = 0.9
"""A cell counts only if the model covers this share of it."""


def compare_regions(
    page: np.ndarray, reference: np.ndarray, covered: np.ndarray
) -> None:
    """Compare mean colour cell by cell, and print the cells and a summary.

    The page's luminance over the reference's, per cell, says whether the light
    is scaled right (near 1 everywhere), counted twice (above 1 everywhere), or
    falls off differently (a gradient across the grid).
    """
    height, width = covered.shape
    columns, rows = GRID
    weights = np.array([0.0722, 0.7152, 0.2126])
    ratios = np.full((rows, columns), np.nan)
    for row in range(rows):
        for column in range(columns):
            cell = (
                slice(row * height // rows, (row + 1) * height // rows),
                slice(column * width // columns, (column + 1) * width // columns),
            )
            if covered[cell].mean() < MIN_COVERED:
                continue
            page_lum = page[cell].reshape(-1, 3).mean(axis=0) @ weights
            reference_lum = reference[cell].reshape(-1, 3).mean(axis=0) @ weights
            ratios[row, column] = page_lum / max(reference_lum, 1.0)
    for row in ratios:
        lg.info("  " + " ".join("  -  " if np.isnan(r) else f"{r:5.2f}" for r in row))
    found = ratios[~np.isnan(ratios)]
    lg.info(
        f"page / reference luminance over {found.size} cells: median "
        f"{np.median(found):.2f}, 10th {np.percentile(found, 10):.2f}, "
        f"90th {np.percentile(found, 90):.2f}"
    )


def check_markers(args: argparse.Namespace, out: Path) -> None:
    """Find each marker in the Cycles frame and compare with Python's projection."""
    cycles = read_image(out / f"{TEST_MODEL_NAME}_cycles.png", cv.IMREAD_UNCHANGED)
    drawn = cycles[..., 3] >= COVERED
    matrix = view_projection_matrix(get_screen(args.screen), np.array(args.eye))
    for point, pixel in zip(
        TEST_MODEL_POINTS,
        project_points(matrix, TEST_MODEL_POINTS, *args.size),
        strict=True,
    ):
        x, y = (round(v) for v in pixel)
        rows = slice(max(0, y - SEARCH_PX), y + SEARCH_PX + 1)
        cols = slice(max(0, x - SEARCH_PX), x + SEARCH_PX + 1)
        found_rows, found_cols = np.nonzero(drawn[rows, cols])
        if len(found_rows) == 0:
            lg.error(
                f"marker at {point.tolist()}: nothing near {pixel.round(1).tolist()}"
            )
            continue
        got = np.array([found_cols.mean() + cols.start, found_rows.mean() + rows.start])
        error = np.linalg.norm(got - pixel)
        lg.info(f"marker at {point.tolist()}: {error:.2f} px from Python's pixel")


def main() -> None:
    """Render both, then compare or check the markers."""
    parser = argparse.ArgumentParser(
        description="Compare a model in the page and Cycles."
    )
    parser.add_argument(
        "name", help="model name, a placement file in the models folder"
    )
    parser.add_argument("--models", type=Path, default=get_abyss_paths().models_fol)
    parser.add_argument("--screen", default="pixel7pro")
    parser.add_argument(
        "--eye",
        type=lambda s: [float(v) for v in s.split(",")],
        default=[0.0, 0.0, 0.3],
    )
    parser.add_argument(
        "--size", type=lambda s: [int(v) for v in s.split("x")], default=[541, 1163]
    )
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument(
        "--blend", action="store_true", help="reference from <name>.blend"
    )
    parser.add_argument(
        "--linear", action="store_true", help="no tone mapping on either side"
    )
    parser.add_argument(
        "--markers", action="store_true", help="check the camera on the test markers"
    )
    args = parser.parse_args()
    out = get_abyss_paths().build_fol / "reference"
    out.mkdir(parents=True, exist_ok=True)
    models = write_test_model() if args.markers else args.models
    name = TEST_MODEL_NAME if args.markers else args.name
    view = write_view(name, models, args, out)
    render_cycles(view, out / f"{name}_cycles.png", args.samples)
    if args.markers:
        check_markers(args, out)
        return
    render_page(name, models, args, out / f"{name}_page.png")
    compare(name, args, out)


if __name__ == "__main__":
    main()
