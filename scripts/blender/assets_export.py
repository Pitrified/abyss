# pyright: reportMissingImports=false
# bpy is not in abyss's environment and ships no stubs; it runs under build_assets.py.
"""Write the scene as a GLB, and read the file back to see what it carries.

The exporter is quiet about what it drops: a procedural node feeding a
Principled input is left out without a warning, and the material arrives flat.
So the written file is read back and every material listed with the textures
and extensions it has, and a material whose textures were expected but are
missing is an error.
"""

import json
from pathlib import Path
import struct

import bpy

GLB_HEADER = struct.Struct("<4sII")
CHUNK_HEADER = struct.Struct("<I4s")


class ExportLostTextureError(RuntimeError):
    """Raised when a baked material comes out of the exporter without its images."""

    def __init__(self, material: str) -> None:
        """Name the material that lost its textures."""
        super().__init__(f"{material}: exported without a base colour texture")


def export_glb(path: Path) -> None:
    """Export every object as one GLB, modifiers applied, images as WebP.

    Args:
        path: The ``.glb`` to write.
    """
    bpy.ops.export_scene.gltf(
        filepath=str(path),
        export_format="GLB",
        export_apply=True,
        export_image_format="WEBP",
        export_materials="EXPORT",
        export_cameras=False,
        export_lights=False,
    )


def glb_json(path: Path) -> dict:
    """Return a GLB's JSON chunk, which follows the 12-byte header."""
    data = path.read_bytes()
    length, _ = CHUNK_HEADER.unpack_from(data, GLB_HEADER.size)
    start = GLB_HEADER.size + CHUNK_HEADER.size
    return json.loads(data[start : start + length])


def describe(path: Path, baked: set[str]) -> list[str]:
    """List what each material in a GLB carries, checking the baked ones.

    Args:
        path: The GLB.
        baked: Names of materials that must carry a base colour texture.

    Returns:
        One line per material.

    Raises:
        ExportLostTextureError: If a baked material has no base colour texture.
    """
    document = glb_json(path)
    lines = []
    for material in document.get("materials", []):
        pbr = material.get("pbrMetallicRoughness", {})
        textures = [
            key
            for key in ("baseColorTexture", "metallicRoughnessTexture")
            if key in pbr
        ]
        textures += [key for key in ("normalTexture",) if key in material]
        extensions = sorted(material.get("extensions", {}))
        name = material["name"]
        if name in baked and "baseColorTexture" not in pbr:
            raise ExportLostTextureError(name)
        lines.append(
            f"{name}: textures {textures or '-'}, extensions {extensions or '-'}"
        )
    size_kb = path.stat().st_size / 1000
    lines.append(
        f"{path.name}: {size_kb:.0f} kB, {len(document.get('images', []))} images"
    )
    return lines
