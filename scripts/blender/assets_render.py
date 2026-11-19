# pyright: reportMissingImports=false
# bpy is not in abyss's environment and ships no stubs; it runs under build_assets.py.
"""A Cycles render of a GLB through the page's view, the reference a frame is judged by.

Everything about the view comes from abyss in one JSON file: the camera at the
eye with the lens shift that makes the panel its image, the model's placement,
both already in Blender's axes, and the files. Nothing here computes a view.

The model is lit only by the environment map, as the page lights it, and the
camera does not see the environment: the film is transparent, and the
background is composited by whoever compares the two frames. AgX is the view
transform on both sides, though Blender's AgX and three.js's are separate
implementations and need not agree to the last digit.
"""

import json
from pathlib import Path
from typing import Any

from assets_bake import use_gpu
import bpy

type BpyObject = Any
"""A Blender datablock; ``bpy`` ships no type stubs."""


def environment(hdr: Path | None) -> None:
    """Light the scene by an equirectangular HDRI, or by a plain grey without one."""
    world = bpy.data.worlds.new("environment")
    bpy.context.scene.world = world
    nodes = world.node_tree.nodes
    background = nodes["Background"]
    if hdr is None:
        background.inputs["Color"].default_value = (0.5, 0.5, 0.5, 1.0)
        return
    texture = nodes.new("ShaderNodeTexEnvironment")
    texture.image = bpy.data.images.load(str(hdr))
    world.node_tree.links.new(texture.outputs["Color"], background.inputs["Color"])


def place(objects: list[BpyObject], placement: dict) -> None:
    """Parent imported objects to an empty carrying the model's placement."""
    root = bpy.data.objects.new("placement", None)
    bpy.context.scene.collection.objects.link(root)
    root.rotation_mode = "QUATERNION"
    root.location = placement["location"]
    root.rotation_quaternion = placement["rotation_quaternion"]
    root.scale = (placement["scale"],) * 3
    for obj in objects:
        if obj.parent is None:
            obj.parent = root


def camera(view: dict) -> None:
    """Add the camera abyss described and make it the scene's."""
    data = bpy.data.cameras.new("eye")
    data.lens = view["lens"]
    data.sensor_width = view["sensor_width"]
    data.sensor_fit = view["sensor_fit"]
    data.shift_x = view["shift_x"]
    data.shift_y = view["shift_y"]
    data.clip_start = view["clip_start"]
    data.clip_end = view["clip_end"]
    obj = bpy.data.objects.new("eye", data)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = view["location"]
    obj.rotation_euler = view["rotation_euler"]
    scene = bpy.context.scene
    scene.camera = obj
    scene.render.resolution_x, scene.render.resolution_y = view["resolution"]
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x, scene.render.pixel_aspect_y = view["pixel_aspect"]


def render_reference(view_file: Path, out: Path, samples: int) -> None:
    """Render the view a JSON file from abyss describes, to a PNG with alpha.

    A ``.glb`` model is imported and lit by the environment alone, as the
    page lights it. A ``.blend`` is a scene with its own lamps and materials,
    rendered as it is: the reference for baked light.

    Args:
        view_file: ``camera``, ``placement``, ``model`` and ``environment``.
        out: The PNG to write.
        samples: Cycles samples; 32 is clean on matte surfaces.
    """
    view = json.loads(view_file.read_text())
    if view["model"].endswith(".blend"):
        bpy.ops.wm.open_mainfile(filepath=view["model"])
        for obj in [o for o in bpy.data.objects if o.type == "CAMERA"]:
            bpy.data.objects.remove(obj)
        roots = [o for o in bpy.context.scene.objects if o.parent is None]
        place(roots, view["placement"])
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        environment(Path(view["environment"]) if view["environment"] else None)
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=view["model"])
        place([obj for obj in bpy.data.objects if obj not in before], view["placement"])
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    use_gpu()
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.render.film_transparent = True
    scene.view_settings.view_transform = view.get("view_transform", "AgX")
    scene.view_settings.look = "None"
    camera(view["camera"])
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.filepath = str(out)
    bpy.ops.render.render(write_still=True)
    print(f"reference {out} {scene.render.resolution_x}x{scene.render.resolution_y}")
