"""A synthetic glTF model at known points, for the browser tests.

Small unlit octahedra, one colour each, at the points the test splat uses, in a
binary glTF (GLB) written here without a glTF library, with a placement file
beside it that leaves them where they are. A test projects the points with
Python and looks for each colour at that pixel in the frame three.js drew, the
model path's version of the splat readback: it catches a mirrored or flipped
frame, a node transform lost on the way, or a camera left at the wrong point.

Why each choice:

- **Unlit** (``KHR_materials_unlit``). Its colour is the material's colour,
  with no light to depend on, so the pixel is predictable: the page tone maps
  it with AgX and encodes it as sRGB, and :mod:`abyss.ui.tonemap` predicts both.
- **Mid-tone colours**, not pure primaries. A primary reads the same through a
  wrong transfer curve; a mid-tone does not.
- **Node translations.** Every octahedron is one mesh at the origin, moved by
  its node, so the transforms in the file are exercised and not only the vertices.
- **One textured marker.** Its colour is only in an embedded PNG, its factor
  white, so a page that fails to load a GLB's images draws it white. The
  ``connect-src`` policy once blocked exactly that, with nothing but a console line.

Run as ``python -m abyss.ui.model`` to write it by hand.
"""

import json
from pathlib import Path
import struct

import cv2 as cv
from loguru import logger as lg
import numpy as np

from abyss.params.abyss_params import get_abyss_paths
from abyss.ui.splat import IDENTITY_PLACEMENT
from abyss.ui.splat import TEST_SPLAT_POINTS
from abyss.ui.tonemap import srgb_decode
from abyss.ui.tonemap import srgb_encode

TEST_MODEL_NAME = "test_markers"

TEST_MODEL_POINTS = TEST_SPLAT_POINTS
"""Screen-frame centres, metres: the test splat's, behind ``g7_internal``'s panel."""

TEST_MODEL_COLOURS_LINEAR = np.array(
    [
        [0.60, 0.04, 0.03],
        [0.05, 0.35, 0.04],
        [0.04, 0.08, 0.55],
        [0.20, 0.20, 0.20],
        [0.70, 0.40, 0.05],
    ]
)
"""One colour per point, scene-linear RGB as a glTF ``baseColorFactor`` holds it."""

TEXTURED_MARKER = 3
"""The marker whose colour comes from an embedded texture instead of its factor."""

TEXTURE_PX = 2

MARKER_RADIUS_M = 0.006
"""Centre to each vertex of an octahedron."""

GLB_MAGIC = b"glTF"
GLB_VERSION = 2
CHUNK_JSON = b"JSON"
CHUNK_BIN = b"BIN\x00"

FLOAT = 5126
UNSIGNED_SHORT = 5123
ARRAY_BUFFER = 34962
ELEMENT_ARRAY_BUFFER = 34963

OCTAHEDRON_VERTICES = np.array(
    [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
    dtype=float,
)
OCTAHEDRON_FACES = np.array(
    [
        [0, 2, 4],
        [2, 1, 4],
        [1, 3, 4],
        [3, 0, 4],
        [2, 0, 5],
        [1, 2, 5],
        [3, 1, 5],
        [0, 3, 5],
    ],
    dtype=np.uint16,
)
"""Counter-clockwise seen from outside, glTF's front face."""


def padded(data: bytes, fill: bytes) -> bytes:
    """Pad a chunk to a multiple of four bytes, as GLB requires."""
    return data + fill * (-len(data) % 4)


def texel_bgr(colour_linear: np.ndarray) -> np.ndarray:
    """Return a linear colour as the 8-bit sRGB texel a texture stores, BGR."""
    return np.round(srgb_encode(colour_linear) * 255)[::-1].astype(np.uint8)


def drawn_colours_linear() -> np.ndarray:
    """Return each marker's colour as the page shades it, the texel's after decoding.

    Returns:
        ``(N, 3)`` linear RGB: the factors, and for :data:`TEXTURED_MARKER` the
        colour its 8-bit texel decodes to.
    """
    colours = TEST_MODEL_COLOURS_LINEAR.copy()
    texel = texel_bgr(colours[TEXTURED_MARKER])[::-1] / 255
    colours[TEXTURED_MARKER] = srgb_decode(texel)
    return colours


def write_glb(path: Path, document: dict, binary: bytes) -> None:
    """Write a GLB: a header, the JSON chunk and the binary chunk.

    Args:
        path: The file to write.
        document: The glTF JSON; its one buffer is ``binary``.
        binary: The buffer's bytes.
    """
    text = padded(json.dumps(document, separators=(",", ":")).encode(), b" ")
    blob = padded(binary, b"\x00")
    chunks = struct.pack("<I4s", len(text), CHUNK_JSON) + text
    chunks += struct.pack("<I4s", len(blob), CHUNK_BIN) + blob
    header = struct.pack("<4sII", GLB_MAGIC, GLB_VERSION, 12 + len(chunks))
    path.write_bytes(header + chunks)


def markers_document(
    points: np.ndarray, colours_linear: np.ndarray, radius_m: float
) -> tuple[dict, bytes]:
    """Describe one unlit octahedron per point, as glTF JSON and its buffer.

    Args:
        points: ``(N, 3)`` centres, metres.
        colours_linear: ``(N, 3)`` linear RGB, 0 to 1.
        radius_m: Centre to vertex.

    Returns:
        The glTF document and the bytes of its one buffer.
    """
    positions = (OCTAHEDRON_VERTICES * radius_m).astype("<f4")
    uvs = np.full((len(positions), 2), 0.5, dtype="<f4")
    indices = OCTAHEDRON_FACES.astype("<u2")
    texels = np.tile(
        texel_bgr(colours_linear[TEXTURED_MARKER]), (TEXTURE_PX, TEXTURE_PX, 1)
    )
    png = cv.imencode(".png", texels)[1].tobytes()
    index_bytes = padded(indices.tobytes(), b"\x00")
    offsets = np.cumsum([0, len(index_bytes), positions.nbytes, uvs.nbytes])
    binary = index_bytes + positions.tobytes() + uvs.tobytes() + png
    materials = []
    for i, colour in enumerate(colours_linear):
        pbr = {"baseColorFactor": [*map(float, colour), 1.0], "metallicFactor": 0.0}
        if i == TEXTURED_MARKER:
            pbr = {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "baseColorTexture": {"index": 0},
                "metallicFactor": 0.0,
            }
        materials.append(
            {"pbrMetallicRoughness": pbr, "extensions": {"KHR_materials_unlit": {}}}
        )
    primitive = {"attributes": {"POSITION": 1, "TEXCOORD_0": 2}, "indices": 0}
    document = {
        "asset": {"version": "2.0", "generator": "abyss.ui.model"},
        "extensionsUsed": ["KHR_materials_unlit"],
        "scene": 0,
        "scenes": [{"nodes": list(range(len(points)))}],
        "nodes": [
            {"mesh": i, "translation": [*map(float, point)]}
            for i, point in enumerate(points)
        ],
        "meshes": [
            {"primitives": [{**primitive, "material": i}]} for i in range(len(points))
        ],
        "materials": materials,
        "images": [{"bufferView": 3, "mimeType": "image/png"}],
        "samplers": [{"magFilter": 9728, "minFilter": 9728}],
        "textures": [{"source": 0, "sampler": 0}],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": UNSIGNED_SHORT,
                "count": int(indices.size),
                "type": "SCALAR",
            },
            {
                "bufferView": 1,
                "componentType": FLOAT,
                "count": len(positions),
                "type": "VEC3",
                "min": positions.min(axis=0).tolist(),
                "max": positions.max(axis=0).tolist(),
            },
            {
                "bufferView": 2,
                "componentType": FLOAT,
                "count": len(uvs),
                "type": "VEC2",
            },
        ],
        "bufferViews": [
            {
                "buffer": 0,
                "byteOffset": 0,
                "byteLength": indices.nbytes,
                "target": ELEMENT_ARRAY_BUFFER,
            },
            {
                "buffer": 0,
                "byteOffset": int(offsets[1]),
                "byteLength": positions.nbytes,
                "target": ARRAY_BUFFER,
            },
            {
                "buffer": 0,
                "byteOffset": int(offsets[2]),
                "byteLength": uvs.nbytes,
                "target": ARRAY_BUFFER,
            },
            {"buffer": 0, "byteOffset": int(offsets[3]), "byteLength": len(png)},
        ],
        "buffers": [{"byteLength": len(binary)}],
    }
    return document, binary


def write_test_model(folder: Path | None = None) -> Path:
    """Write the test model and its placement file.

    Args:
        folder: Where to write; defaults to the build folder's ``models/``.

    Returns:
        The folder, which holds ``<TEST_MODEL_NAME>.glb`` and ``.json``.
    """
    folder = folder or get_abyss_paths().test_models_fol
    folder.mkdir(parents=True, exist_ok=True)
    glb = folder / f"{TEST_MODEL_NAME}.glb"
    document, binary = markers_document(
        TEST_MODEL_POINTS, TEST_MODEL_COLOURS_LINEAR, MARKER_RADIUS_M
    )
    write_glb(glb, document, binary)
    placement = {"file": glb.name, **IDENTITY_PLACEMENT}
    (folder / f"{TEST_MODEL_NAME}.json").write_text(json.dumps(placement) + "\n")
    lg.info(f"Wrote {glb}")
    return folder


if __name__ == "__main__":
    write_test_model()
