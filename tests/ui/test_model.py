"""Test the synthetic glTF model's GLB file and placement file."""

import json
from pathlib import Path
import struct

import cv2 as cv
import numpy as np

from abyss.ui.model import OCTAHEDRON_FACES
from abyss.ui.model import OCTAHEDRON_VERTICES
from abyss.ui.model import TEST_MODEL_COLOURS_LINEAR
from abyss.ui.model import TEST_MODEL_NAME
from abyss.ui.model import TEST_MODEL_POINTS
from abyss.ui.model import TEXTURED_MARKER
from abyss.ui.model import write_test_model
from abyss.ui.tonemap import srgb_encode


def read_glb(path: Path) -> tuple[dict, bytes]:
    """Split a GLB into its JSON and binary chunks, checking the header."""
    data = path.read_bytes()
    magic, version, length = struct.unpack_from("<4sII", data, 0)
    assert (magic, version, length) == (b"glTF", 2, len(data))
    json_length, json_type = struct.unpack_from("<I4s", data, 12)
    assert json_type == b"JSON"
    assert json_length % 4 == 0
    document = json.loads(data[20 : 20 + json_length])
    bin_at = 20 + json_length
    bin_length, bin_type = struct.unpack_from("<I4s", data, bin_at)
    assert bin_type == b"BIN\x00"
    assert bin_length % 4 == 0
    return document, data[bin_at + 8 : bin_at + 8 + bin_length]


def accessor_array(document: dict, binary: bytes, index: int) -> np.ndarray:
    """Read an accessor of floats or unsigned shorts out of the buffer."""
    accessor = document["accessors"][index]
    view = document["bufferViews"][accessor["bufferView"]]
    dtype = "<f4" if accessor["componentType"] == 5126 else "<u2"
    width = {"SCALAR": 1, "VEC3": 3}[accessor["type"]]
    start = view["byteOffset"]
    values = np.frombuffer(binary[start : start + view["byteLength"]], dtype=dtype)
    return values.reshape(accessor["count"], width)


def test_glb_holds_one_unlit_marker_per_point(tmp_path: Path) -> None:
    """Each node puts a marker at its point, in its own colour, unlit."""
    document, _ = read_glb(write_test_model(tmp_path) / f"{TEST_MODEL_NAME}.glb")
    assert document["extensionsUsed"] == ["KHR_materials_unlit"]
    nodes = document["nodes"]
    assert np.allclose([n["translation"] for n in nodes], TEST_MODEL_POINTS)
    for i, (node, colour) in enumerate(
        zip(nodes, TEST_MODEL_COLOURS_LINEAR, strict=True)
    ):
        primitive = document["meshes"][node["mesh"]]["primitives"][0]
        material = document["materials"][primitive["material"]]
        assert "KHR_materials_unlit" in material["extensions"]
        pbr = material["pbrMetallicRoughness"]
        if i == TEXTURED_MARKER:
            assert pbr["baseColorFactor"] == [1.0, 1.0, 1.0, 1.0]
            assert "baseColorTexture" in pbr
            assert "TEXCOORD_0" in primitive["attributes"]
        else:
            assert np.allclose(pbr["baseColorFactor"], [*colour, 1])


def test_textured_marker_carries_its_colour_in_an_embedded_png(tmp_path: Path) -> None:
    """The texture is a PNG in the buffer, its texels the colour sRGB encoded."""
    document, binary = read_glb(write_test_model(tmp_path) / f"{TEST_MODEL_NAME}.glb")
    (image,) = document["images"]
    assert image["mimeType"] == "image/png"
    view = document["bufferViews"][image["bufferView"]]
    png = binary[view["byteOffset"] : view["byteOffset"] + view["byteLength"]]
    texels = cv.imdecode(np.frombuffer(png, np.uint8), cv.IMREAD_COLOR)
    assert texels is not None
    want = np.round(srgb_encode(TEST_MODEL_COLOURS_LINEAR[TEXTURED_MARKER]) * 255)
    assert (texels[..., ::-1] == want).all()


def test_geometry_reads_back_with_bounds_and_outward_faces(tmp_path: Path) -> None:
    """Positions and indices round-trip; min and max agree; faces point outward."""
    document, binary = read_glb(write_test_model(tmp_path) / f"{TEST_MODEL_NAME}.glb")
    assert document["buffers"][0]["byteLength"] <= len(binary)
    indices = accessor_array(document, binary, 0).reshape(-1, 3)
    positions = accessor_array(document, binary, 1)
    assert (indices == OCTAHEDRON_FACES).all()
    accessor = document["accessors"][1]
    assert np.allclose(accessor["min"], positions.min(axis=0))
    assert np.allclose(accessor["max"], positions.max(axis=0))
    assert np.allclose(positions / np.abs(positions).max(), OCTAHEDRON_VERTICES)
    a, b, c = (positions[indices[:, k]] for k in range(3))
    normals = np.cross(b - a, c - a)
    assert ((normals * (a + b + c)).sum(axis=1) > 0).all()


def test_placement_names_the_file_and_leaves_it_in_place(tmp_path: Path) -> None:
    """The placement file points at the GLB with an identity transform."""
    folder = write_test_model(tmp_path)
    placement = json.loads((folder / f"{TEST_MODEL_NAME}.json").read_text())
    assert placement == {
        "file": f"{TEST_MODEL_NAME}.glb",
        "position": [0, 0, 0],
        "quaternion": [0, 0, 0, 1],
        "scale": 1,
    }
