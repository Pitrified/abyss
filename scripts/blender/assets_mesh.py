# pyright: reportMissingImports=false
# bpy is not in abyss's environment and ships no stubs; it runs under build_assets.py.
"""Meshes for the asset builder: boxes, cylinders and spheres with real edges.

Blender is ``+Z`` up, and the glTF exporter turns it to ``+Y`` up, so a model's
front, the side the viewer sees through the panel, is Blender's ``-Y``.

Every part is built at its real size in metres, with the scale applied, so a
procedural figure in object coordinates has one scale on every part. Edges are
rounded by a Bevel modifier, about 1.5 mm, because a knife edge reads as
computed: a real edge catches a thin highlight. The modifier is applied on
export, so the rounding is geometry in the file, not a shader effect that the
exporter would drop.
"""

import math
from typing import Any

import bpy

type BpyObject = Any
"""A Blender datablock; ``bpy`` ships no type stubs."""

EDGE_M = 0.0015
"""Rounding on every hard edge."""

EDGE_SEGMENTS = 3

SHARP_ANGLE_DEG = 30.0
"""Edges sharper than this stay hard in the shading; softer ones are smoothed."""

ROUND_SIDES = 64
"""Sides on a round part: fewer show as facets on a highlight."""


def empty_scene() -> None:
    """Start from a scene with nothing in it, metres, Cycles."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.render.engine = "CYCLES"


def finished(obj: BpyObject, material: BpyObject, *, edge_m: float = EDGE_M) -> None:
    """Give a part its material, smooth shading with hard edges kept, and a bevel.

    Args:
        obj: A mesh object with its transform applied.
        material: The material it wears.
        edge_m: Bevel width; 0 for a part with no hard edges, a sphere.
    """
    mesh = obj.data
    mesh.materials.append(material)
    mesh.shade_smooth()
    mesh.set_sharp_from_angle(angle=math.radians(SHARP_ANGLE_DEG))
    if edge_m > 0:
        bevel = obj.modifiers.new(name="round", type="BEVEL")
        bevel.width = edge_m
        bevel.segments = EDGE_SEGMENTS
        bevel.limit_method = "ANGLE"
        bevel.harden_normals = True


def apply_transform(obj: BpyObject) -> None:
    """Bake the object's scale and rotation into its mesh, keeping its location."""
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(state=True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)


def box(
    name: str, size: tuple[float, float, float], at: tuple[float, float, float]
) -> BpyObject:
    """Add a box standing on ``at``, ``size`` as width, depth, height in metres."""
    height = size[2]
    bpy.ops.mesh.primitive_cube_add(size=1, location=(at[0], at[1], at[2] + height / 2))
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size
    apply_transform(obj)
    return obj


def cylinder(
    name: str, radius: float, height: float, at: tuple[float, float, float]
) -> BpyObject:
    """Add an upright cylinder standing on ``at``."""
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=ROUND_SIDES,
        radius=radius,
        depth=height,
        location=(at[0], at[1], at[2] + height / 2),
    )
    obj = bpy.context.active_object
    obj.name = name
    return obj


def sphere(name: str, radius: float, at: tuple[float, float, float]) -> BpyObject:
    """Add a sphere resting on ``at``."""
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=ROUND_SIDES,
        ring_count=ROUND_SIDES // 2,
        radius=radius,
        location=(at[0], at[1], at[2] + radius),
    )
    obj = bpy.context.active_object
    obj.name = name
    return obj
