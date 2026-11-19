# pyright: reportMissingImports=false
# bpy is not in abyss's environment and ships no stubs; it runs under build_assets.py.
"""Materials for the asset builder: plain Principled ones, and a procedural wood.

A colour is written as the hex it is chosen by, which is display-referred, and
a shader input is scene-linear, so every hex goes through :func:`linear` first.
Skipping it renders every colour pale.

Roughness carries most of what tells materials apart, and almost everything
indoors is matte: wood and fabric sit around 0.45 to 0.6. A surface that is too
shiny invents creases in itself, so check roughness before suspecting a mesh.

A plain material exports to glTF as it is. The wood is a node graph, which the
exporter drops without a word, so it is baked to images before export
(:mod:`assets_bake`).
"""

from typing import Any

import bpy

type BpyObject = Any
"""A Blender datablock; ``bpy`` ships no type stubs."""

SRGB_KNEE = 0.04045
"""Below this display value the sRGB curve is a straight line."""

GLASS_IOR = 1.45
"""Soda-lime glass; also the value to restore after a spec-gloss glTF import."""


def linear(hex_colour: str) -> tuple[float, float, float]:
    """Return a display hex, ``#rrggbb``, as scene-linear RGB."""
    r, g, b = (
        c / 12.92 if c <= SRGB_KNEE else ((c + 0.055) / 1.055) ** 2.4
        for c in (int(hex_colour[i : i + 2], 16) / 255 for i in (1, 3, 5))
    )
    return r, g, b


def principled(
    name: str,
    hex_colour: str,
    roughness: float,
    *,
    metallic: float = 0.0,
    transmission: float = 0.0,
) -> BpyObject:
    """Make a constant Principled material, which glTF carries as it is.

    Args:
        name: Material name, kept in the glTF.
        hex_colour: Base colour as chosen, display-referred.
        roughness: 0 a mirror, 1 chalk.
        metallic: 1 for a metal, 0 otherwise; between is rarely physical.
        transmission: 1 for glass, exported as ``KHR_materials_transmission``.

    Returns:
        The material.
    """
    material = bpy.data.materials.new(name)
    shader = material.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (*linear(hex_colour), 1.0)
    shader.inputs["Roughness"].default_value = roughness
    shader.inputs["Metallic"].default_value = metallic
    shader.inputs["Transmission Weight"].default_value = transmission
    shader.inputs["IOR"].default_value = GLASS_IOR
    return material


WOOD_EARLY = "#c9955e"
"""The pale wood between rings."""
WOOD_LATE = "#7b5232"
"""The darker latewood that draws each ring."""
WOOD_RING_SCALE = 160.0
"""Rings per unit of the wave texture: about one every 6 mm, in metres."""
WOOD_DISTORTION = 6.0
"""How far the rings wander; at 0 they are perfect circles."""
WOOD_ROUGHNESS = (0.42, 0.52)
"""A matte varnish, wandering over patches so one roughness does not look computed."""
WOOD_BUMP = 0.02
"""Strength of the ring relief: felt in a highlight, not seen face on."""


def wood(name: str) -> BpyObject:
    """Make a procedural wood: rings around the part's x axis, in object metres.

    A log's rings are cylinders around its axis, so a board cut along it shows
    stripes on its sides and arcs where the cut crosses the rings. The rings
    are a Wave texture of type ``RINGS`` around ``X``, wandered by its own
    distortion, with the log's axis moved off the part so no face shows the
    centre. Object coordinates, because every part is built at its real size.

    Args:
        name: Material name.

    Returns:
        The material, a node graph that must be baked before export.
    """
    material = bpy.data.materials.new(name)
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    shader = nodes["Principled BSDF"]

    coords = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Location"].default_value = (0.0, 0.31, -0.23)
    links.new(coords.outputs["Object"], mapping.inputs["Vector"])

    rings = nodes.new("ShaderNodeTexWave")
    rings.wave_type = "RINGS"
    rings.rings_direction = "X"
    rings.inputs["Scale"].default_value = WOOD_RING_SCALE
    rings.inputs["Distortion"].default_value = WOOD_DISTORTION
    rings.inputs["Detail"].default_value = 3.0
    rings.inputs["Detail Scale"].default_value = 0.4
    links.new(mapping.outputs["Vector"], rings.inputs["Vector"])

    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (*linear(WOOD_LATE), 1.0)
    ramp.color_ramp.elements[1].position = 0.75
    ramp.color_ramp.elements[1].color = (*linear(WOOD_EARLY), 1.0)
    links.new(rings.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], shader.inputs["Base Color"])

    patches = nodes.new("ShaderNodeTexNoise")
    patches.inputs["Scale"].default_value = 4.0
    links.new(coords.outputs["Object"], patches.inputs["Vector"])
    rough = nodes.new("ShaderNodeMapRange")
    rough.inputs["To Min"].default_value = WOOD_ROUGHNESS[0]
    rough.inputs["To Max"].default_value = WOOD_ROUGHNESS[1]
    links.new(patches.outputs["Fac"], rough.inputs["Value"])
    links.new(rough.outputs["Result"], shader.inputs["Roughness"])

    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = WOOD_BUMP
    links.new(rings.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], shader.inputs["Normal"])
    return material
