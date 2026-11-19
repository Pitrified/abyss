# pyright: reportMissingImports=false
# bpy is not in abyss's environment and ships no stubs; it runs under build_assets.py.
"""Bake a procedural material into images, so glTF can carry it.

The exporter keeps only Principled inputs that are constants or image textures.
Baking renders the node graph over the part's surface into images laid out on
its UV map: base colour, roughness, and a tangent-space normal map for the
relief. The part then wears a material made of those images, which exports.

The cost is memory and resolution: a 1024 map is 4 MB on the GPU, more with
mipmaps, whatever its file size, and the detail is fixed by it.

Images are written with ``Image.save``, which writes the pixels as they are.
``save_render`` would pass them through the scene's view transform, AgX, and
grey every colour.
"""

from pathlib import Path
from typing import Any

import bpy

type BpyObject = Any
"""A Blender datablock; ``bpy`` ships no type stubs."""

BAKE_SIZE = 1024
BAKE_MARGIN_PX = 8
"""Colour bled past each UV island's edge, so mipmaps do not pull in the gap."""
UV_ISLAND_MARGIN = 0.02
BAKE_SAMPLES = 16
"""A bake of material values, no light: a few samples settle it."""


def use_gpu() -> None:
    """Render and bake on the CUDA device when there is one, else the CPU."""
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "CUDA"
    prefs.get_devices()
    found = False
    for device in prefs.devices:
        device.use = device.type == "CUDA"
        found = found or device.use
    bpy.context.scene.cycles.device = "GPU" if found else "CPU"


def unwrap(obj: BpyObject) -> None:
    """Apply the part's modifiers and give it a UV map without overlaps."""
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(state=True)
    bpy.context.view_layer.objects.active = obj
    for modifier in list(obj.modifiers):
        bpy.ops.object.modifier_apply(modifier=modifier.name)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(island_margin=UV_ISLAND_MARGIN)
    bpy.ops.object.mode_set(mode="OBJECT")


def bake_one(obj: BpyObject, kind: str, image: BpyObject, **options: object) -> None:
    """Bake one pass of the part's material into an image.

    Cycles bakes into the active Image Texture node of the material, which is
    added for the bake, left unconnected, and removed after it.
    """
    tree = obj.active_material.node_tree
    target = tree.nodes.new("ShaderNodeTexImage")
    target.image = image
    tree.nodes.active = target
    bpy.ops.object.bake(type=kind, margin=BAKE_MARGIN_PX, **options)
    tree.nodes.remove(target)


def bake(obj: BpyObject, folder: Path, size: int = BAKE_SIZE) -> BpyObject:
    """Bake a part's procedural material and dress it in the result.

    Args:
        obj: A mesh object wearing one procedural material.
        folder: Where the images are written; the GLB embeds them.
        size: Image side in pixels.

    Returns:
        The new material, Principled with image inputs only.
    """
    scene = bpy.context.scene
    scene.cycles.samples = BAKE_SAMPLES
    unwrap(obj)
    name = obj.active_material.name
    images = {}
    for kind, colour_space in (
        ("colour", "sRGB"),
        ("roughness", "Non-Color"),
        ("normal", "Non-Color"),
    ):
        image = bpy.data.images.new(f"{name}_{kind}", size, size)
        image.colorspace_settings.name = colour_space
        images[kind] = image
    bake_one(obj, "DIFFUSE", images["colour"], pass_filter={"COLOR"})
    bake_one(obj, "ROUGHNESS", images["roughness"])
    bake_one(obj, "NORMAL", images["normal"], normal_space="TANGENT")
    for kind, image in images.items():
        image.filepath_raw = str(folder / f"{name}_{kind}.png")
        image.file_format = "PNG"
        image.save()

    baked = bpy.data.materials.new(f"{name}_baked")
    nodes = baked.node_tree.nodes
    links = baked.node_tree.links
    shader = nodes["Principled BSDF"]
    sources = {kind: nodes.new("ShaderNodeTexImage") for kind in images}
    for kind, node in sources.items():
        node.image = images[kind]
    links.new(sources["colour"].outputs["Color"], shader.inputs["Base Color"])
    links.new(sources["roughness"].outputs["Color"], shader.inputs["Roughness"])
    normal_map = nodes.new("ShaderNodeNormalMap")
    links.new(sources["normal"].outputs["Color"], normal_map.inputs["Color"])
    links.new(normal_map.outputs["Normal"], shader.inputs["Normal"])
    obj.data.materials.clear()
    obj.data.materials.append(baked)
    return baked
