# pyright: reportMissingImports=false
# bpy is not in abyss's environment and ships no stubs; it runs under build_assets.py.
"""A small room at real size, its light baked into one light map, for the page.

The panel is a hole in the room's front wall. Blender's ``y = 0`` is the
panel's plane, the room runs back along ``+y`` (away from the viewer), the
floor is ``z = 0``, and the hole is centred ``PANEL_HEIGHT_M`` up. The front
wall exists for the bake and for a Cycles reference, so the light does not
leave by a missing wall; it is not exported, because a room shrunk about the
panel (the dollhouse) has to be seen without it.

The light is baked, not drawn: a sky plane outside the window, a ceiling lamp
and a floor lamp light the bake and are not exported, apart from the sky plane
and the lamp shades, which are seen. Every surface that takes diffuse light
carries a second UV set, ``lightmap``, packed into one atlas for the whole
room, and the bake writes the diffuse light (direct and indirect, without the
surface colour) into it. glTF has no light map slot, so the atlas rides in the
occlusion slot through Blender's "glTF Material Output" group, on that second
UV set; the page moves it to three's ``lightMap``. Metal and glass take no
diffuse light, so they carry no light map and light themselves from the
environment map alone.

The atlas is light, which is not bounded by 1; it is scaled by its 99.9th
percentile into range and stored as 8-bit sRGB for precision in the darks. The
scale goes to the placement file, times pi: three's light map is irradiance,
and Cycles' diffuse light pass is irradiance over pi.
"""

import math
from pathlib import Path
from typing import Any

import assets_bake
import assets_material
import assets_mesh
import bpy
import numpy as np

type BpyObject = Any
"""A Blender datablock; ``bpy`` ships no type stubs."""

ROOM_M = (3.2, 3.5, 2.7)
"""Width (x), depth (y, away from the viewer) and height (z), metres."""

WALL_M = 0.12
PANEL_HEIGHT_M = 1.3
"""Height of the panel's centre above the floor: an eye a little below standing."""

WINDOW_M = (1.3, 1.3, 0.9, 1.2)
"""Left wall window: width, height, sill height, and its centre's distance back."""

LIGHT_MAP_UV = "lightmap"
LIGHT_MAP_SIZE = 2048
LIGHT_MAP_SAMPLES = 1024
"""Cycles does not denoise a bake, so the noise in the bounce light is only
beaten by samples; 256 left the walls blotchy."""
LIGHT_MAP_PERCENTILE = 99.9
"""The atlas is scaled so this share of its texels fit in range; the rest clip."""

GLTF_OUTPUT_GROUP = "glTF Material Output"
"""The node group name Blender's glTF exporter reads extra outputs from."""

ENVIRONMENT_SIZE = (1024, 512)
ENVIRONMENT_SAMPLES = 128
PANORAMA_FACING = (math.pi / 2, 0.0, -math.pi / 2)
"""Puts Blender ``+X`` at the panorama's centre and ``+Y`` at its first quarter,
which is three.js's equirectangular convention (``+X`` centre, ``-Z`` quarter)."""

SKY_STRENGTH = 6.0
CEILING_WATTS = 60.0
FLOOR_LAMP_WATTS = 25.0
WARM = (1.0, 0.82, 0.62)
SKY = (0.75, 0.86, 1.0)


def emitter(
    name: str, colour: tuple[float, float, float], strength: float
) -> BpyObject:
    """Make a material that only emits light, as a sky or a lit shade does."""
    material = bpy.data.materials.new(name)
    shader = material.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    shader.inputs["Emission Color"].default_value = (*colour, 1.0)
    shader.inputs["Emission Strength"].default_value = strength
    return material


def wall_with_hole(
    name: str,
    material: BpyObject,
    span: tuple[float, float],
    hole: tuple[float, float, float, float],
    *,
    plane: str,
    at: float,
) -> list[BpyObject]:
    """Build a wall as four boxes around a rectangular hole.

    Args:
        name: Prefix for the four parts.
        material: What the wall wears.
        span: The wall's extent along its horizontal axis, (from, to), and the
            room's height is the vertical extent.
        hole: Centre along the wall, centre height, width, height.
        plane: ``"xz"`` for a front or back wall, ``"yz"`` for a side wall.
        at: The wall's inner face, along the axis it faces; the wall stands
            on the outer side of it, so the front wall is in front of the
            panel's plane and the sides of its hole never enter the view.

    Returns:
        The four parts.
    """
    low, high = span
    centre, middle, width, height = hole
    top = ROOM_M[2]
    pieces = [
        (low, centre - width / 2, 0.0, top),
        (centre + width / 2, high, 0.0, top),
        (centre - width / 2, centre + width / 2, 0.0, middle - height / 2),
        (centre - width / 2, centre + width / 2, middle + height / 2, top),
    ]
    parts = []
    for i, (a, b, bottom, upper) in enumerate(pieces):
        if b - a <= 0 or upper - bottom <= 0:
            continue
        if plane == "xz":
            size = (b - a, WALL_M, upper - bottom)
            origin = ((a + b) / 2, at - WALL_M / 2, bottom)
        else:
            size = (WALL_M, b - a, upper - bottom)
            origin = (at - WALL_M / 2, (a + b) / 2, bottom)
        part = assets_mesh.box(f"{name}_{i}", size, origin)
        assets_mesh.finished(part, material, edge_m=0)
        parts.append(part)
    return parts


def build_room(hole_m: tuple[float, float], parts: list[BpyObject]) -> dict:
    """Build the room around the test parts, which stand on its table.

    Args:
        hole_m: The panel's width and height, the front wall's hole.
        parts: The test parts, standing on ``z = 0`` around the origin; they
            are moved onto the table.

    Returns:
        ``lit``, the objects that take a light map, and ``unexported``, the
        front wall and the lamps.
    """
    shell = build_shell(hole_m)
    furniture = build_furniture()
    for part in parts:
        part.location.y += 1.9
        part.location.z += 0.75
    return {
        "lit": shell["lit"] + furniture["lit"],
        "unexported": shell["unexported"] + furniture["unexported"],
    }


def build_shell(hole_m: tuple[float, float]) -> dict:
    """Build floor, ceiling, walls, the window's sky, the door and the rug."""
    width, depth, height = ROOM_M
    plaster = assets_material.principled("plaster", "#e6e1d8", 0.9)
    ceiling_paint = assets_material.principled("ceiling", "#f2efe9", 0.95)
    door_paint = assets_material.principled("door_paint", "#d9d4ca", 0.5)
    rug_wool = assets_material.principled("rug", "#8a4b3a", 0.95)
    lit, unexported = [], []

    floor = assets_mesh.box("floor", (width, depth, 0.02), (0.0, depth / 2, -0.02))
    assets_mesh.finished(floor, assets_material.wood("floor_wood"), edge_m=0)
    ceiling = assets_mesh.box("ceiling", (width, depth, 0.02), (0.0, depth / 2, height))
    assets_mesh.finished(ceiling, ceiling_paint, edge_m=0)
    back = assets_mesh.box(
        "back_wall", (width, WALL_M, height), (0.0, depth + WALL_M / 2, 0.0)
    )
    assets_mesh.finished(back, plaster, edge_m=0)
    right = assets_mesh.box(
        "right_wall", (WALL_M, depth, height), (width / 2 + WALL_M / 2, depth / 2, 0.0)
    )
    assets_mesh.finished(right, plaster, edge_m=0)
    lit += [floor, ceiling, back, right]

    window_w, window_h, sill, window_back = WINDOW_M
    left = wall_with_hole(
        "left_wall",
        plaster,
        (0.0, depth),
        (window_back, sill + window_h / 2, window_w, window_h),
        plane="yz",
        at=-width / 2,
    )
    lit += left
    front = wall_with_hole(
        "front_wall",
        plaster,
        (-width / 2, width / 2),
        (0.0, PANEL_HEIGHT_M, hole_m[0] * 1.02, hole_m[1] * 1.02),
        plane="xz",
        at=0.0,
    )
    unexported += front

    sky = assets_mesh.box(
        "sky",
        (0.02, window_w * 3, window_h * 3),
        (-width / 2 - 0.8, window_back, sill - window_h),
    )
    assets_mesh.finished(sky, emitter("sky", SKY, SKY_STRENGTH), edge_m=0)

    door = assets_mesh.box("door", (0.04, 0.84, 2.04), (width / 2 - 0.02, 2.4, 0.0))
    assets_mesh.finished(door, door_paint)
    handle = assets_mesh.cylinder(
        "door_handle", 0.012, 0.11, (width / 2 - 0.07, 2.08, 1.0)
    )
    handle.rotation_euler = (math.pi / 2, 0.0, 0.0)
    assets_mesh.finished(
        handle, assets_material.principled("handle", "#c4bfb7", 0.3, metallic=1.0)
    )
    rug = assets_mesh.box("rug", (1.8, 1.3, 0.01), (0.0, 1.9, 0.0))
    assets_mesh.finished(rug, rug_wool, edge_m=0.003)
    lit += [door, rug]
    return {"lit": lit, "unexported": unexported}


def build_furniture() -> dict:
    """Build the table, chair, shelf with books and floor lamp, and the lamps."""
    _, depth, height = ROOM_M
    chair_paint = assets_material.principled("chair_paint", "#2f4a3a", 0.6)
    lit, unexported = [], []
    table_wood = assets_material.wood("table_wood")
    table = [assets_mesh.box("table_top", (1.2, 0.7, 0.04), (0.0, 1.9, 0.71))]
    for i, (x, y) in enumerate(((-0.55, 1.6), (0.55, 1.6), (-0.55, 2.2), (0.55, 2.2))):
        table.append(assets_mesh.box(f"table_leg_{i}", (0.05, 0.05, 0.71), (x, y, 0.0)))
    table_obj = join(table, "table")
    assets_mesh.finished(table_obj, table_wood)
    lit.append(table_obj)

    chair = [
        assets_mesh.box("chair_seat", (0.44, 0.42, 0.04), (0.0, 2.55, 0.44)),
        assets_mesh.box("chair_back", (0.44, 0.04, 0.42), (0.0, 2.74, 0.48)),
    ]
    for i, (x, y) in enumerate(
        ((-0.19, 2.37), (0.19, 2.37), (-0.19, 2.73), (0.19, 2.73))
    ):
        chair.append(
            assets_mesh.box(f"chair_leg_{i}", (0.035, 0.035, 0.44), (x, y, 0.0))
        )
    chair_obj = join(chair, "chair")
    assets_mesh.finished(chair_obj, chair_paint)
    lit.append(chair_obj)

    shelf_wood = assets_material.wood("shelf_wood")
    shelf = []
    for i, z in enumerate((0.9, 1.3, 1.7)):
        shelf.append(
            assets_mesh.box(
                f"shelf_board_{i}", (1.0, 0.26, 0.025), (0.0, depth - 0.13, z)
            )
        )
    for i, x in enumerate((-0.49, 0.49)):
        shelf.append(
            assets_mesh.box(
                f"shelf_side_{i}", (0.025, 0.26, 0.85), (x, depth - 0.13, 0.875)
            )
        )
    shelf_obj = join(shelf, "shelf")
    assets_mesh.finished(shelf_obj, shelf_wood)
    lit.append(shelf_obj)
    lit += books(depth)

    pole = assets_mesh.cylinder("lamp_pole", 0.012, 1.45, (-1.1, depth - 0.45, 0.0))
    assets_mesh.finished(
        pole, assets_material.principled("lamp_metal", "#2b2b2b", 0.4, metallic=1.0)
    )
    base = assets_mesh.cylinder("lamp_base", 0.14, 0.02, (-1.1, depth - 0.45, 0.0))
    assets_mesh.finished(
        base,
        assets_material.principled("lamp_base_metal", "#2b2b2b", 0.4, metallic=1.0),
    )
    shade = assets_mesh.cylinder("lamp_shade", 0.18, 0.26, (-1.1, depth - 0.45, 1.42))
    assets_mesh.finished(shade, emitter("lamp_shade", WARM, 3.0))
    unexported.append(
        lamp_light("floor_lamp", (-1.1, depth - 0.45, 1.55), FLOOR_LAMP_WATTS, 0.15)
    )
    unexported.append(
        lamp_light("ceiling_lamp", (0.0, 1.9, height - 0.05), CEILING_WATTS, 0.4)
    )
    return {"lit": lit, "unexported": unexported}


BOOKS_FROM_M = -0.45
BOOKS_TO_M = 0.35
"""Where a row of books starts and stops along the shelf, metres."""

SRGB_LINEAR_KNEE = 0.0031308


def books(depth: float) -> list[BpyObject]:
    """Stand a row of books on each of the shelf's two lower boards."""
    rng = np.random.default_rng(7)
    colours = [
        "#7a2e2e",
        "#2e4a6e",
        "#c9b27a",
        "#3e5e3e",
        "#5a3e6e",
        "#d8d0c0",
        "#2b2b2b",
    ]
    made = []
    for row, z in enumerate((0.925, 1.325)):
        x = BOOKS_FROM_M
        i = 0
        while x < BOOKS_TO_M:
            thick = float(rng.uniform(0.02, 0.045))
            tall = float(rng.uniform(0.2, 0.29))
            book = assets_mesh.box(
                f"book_{row}_{i}", (thick, 0.18, tall), (x + thick / 2, depth - 0.14, z)
            )
            paper = assets_material.principled(
                f"book_{row}_{i}", colours[int(rng.integers(len(colours)))], 0.7
            )
            assets_mesh.finished(book, paper, edge_m=0.001)
            made.append(book)
            x += thick + 0.002
            i += 1
    return made


def join(objects: list[BpyObject], name: str) -> BpyObject:
    """Join parts into one object, so it is baked and drawn as one."""
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(state=True)
    bpy.context.view_layer.objects.active = objects[0]
    bpy.ops.object.join()
    joined = bpy.context.active_object
    joined.name = name
    return joined


def lamp_light(
    name: str, at: tuple[float, float, float], watts: float, radius: float
) -> BpyObject:
    """Add a point lamp, for the bake only."""
    data = bpy.data.lights.new(name, "POINT")
    data.energy = watts
    data.shadow_soft_size = radius
    data.color = WARM
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = at
    return obj


def bake_light_map(lit: list[BpyObject], folder: Path) -> float:
    """Pack one light map atlas over every lit surface, bake it, store it 8-bit.

    Args:
        lit: Objects whose materials take diffuse light.
        folder: Where the image is written; the GLB embeds it.

    Returns:
        The scale the page multiplies the decoded map by: the stored range,
        times pi.
    """
    for obj in lit:
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(state=True)
        bpy.context.view_layer.objects.active = obj
        for modifier in list(obj.modifiers):
            bpy.ops.object.modifier_apply(modifier=modifier.name)
        if not obj.data.uv_layers:
            obj.data.uv_layers.new(name="UVMap")
        layer = obj.data.uv_layers.new(name=LIGHT_MAP_UV)
        obj.data.uv_layers.active = layer
    bpy.ops.object.select_all(action="DESELECT")
    for obj in lit:
        obj.select_set(state=True)
    bpy.context.view_layer.objects.active = lit[0]
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.lightmap_pack(
        PREF_CONTEXT="ALL_FACES", PREF_PACK_IN_ONE=True, PREF_MARGIN_DIV=0.3
    )
    bpy.ops.object.mode_set(mode="OBJECT")

    light = bpy.data.images.new(
        "light_map_float", LIGHT_MAP_SIZE, LIGHT_MAP_SIZE, float_buffer=True
    )
    materials = {slot.material for obj in lit for slot in obj.material_slots}
    targets = []
    for material in materials:
        node = material.node_tree.nodes.new("ShaderNodeTexImage")
        node.image = light
        material.node_tree.nodes.active = node
        targets.append((material, node))
    scene = bpy.context.scene
    scene.cycles.samples = LIGHT_MAP_SAMPLES
    scene.render.bake.use_clear = True
    bpy.ops.object.bake(type="DIFFUSE", pass_filter={"DIRECT", "INDIRECT"}, margin=4)
    for material, node in targets:
        material.node_tree.nodes.remove(node)

    pixels = np.empty(LIGHT_MAP_SIZE * LIGHT_MAP_SIZE * 4, dtype=np.float32)
    light.pixels.foreach_get(pixels)
    rgb = pixels.reshape(-1, 4)[:, :3]
    top = float(np.percentile(rgb[rgb.max(axis=1) > 0], LIGHT_MAP_PERCENTILE))
    stored = bpy.data.images.new("light_map", LIGHT_MAP_SIZE, LIGHT_MAP_SIZE)
    encoded = encode_srgb(np.clip(rgb / top, 0.0, 1.0))
    out = np.concatenate(
        [encoded, np.ones((len(encoded), 1), dtype=np.float32)], axis=1
    )
    stored.colorspace_settings.name = "Non-Color"
    stored.pixels.foreach_set(out.ravel())
    stored.filepath_raw = str(folder / "light_map.png")
    stored.file_format = "PNG"
    stored.save()
    for material in materials:
        wire_occlusion(material, stored)
    return top * math.pi


def encode_srgb(linear: np.ndarray) -> np.ndarray:
    """Return linear 0 to 1 values sRGB encoded, as 8-bit storage wants them."""
    return np.where(
        linear <= SRGB_LINEAR_KNEE,
        linear * 12.92,
        1.055 * np.power(linear, 1 / 2.4) - 0.055,
    ).astype(np.float32)


def output_group() -> BpyObject:
    """Return the "glTF Material Output" node group, making it the first time."""
    group = bpy.data.node_groups.get(GLTF_OUTPUT_GROUP)
    if group is None:
        group = bpy.data.node_groups.new(GLTF_OUTPUT_GROUP, "ShaderNodeTree")
        group.interface.new_socket(
            name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat"
        )
    return group


def wire_occlusion(material: BpyObject, image: BpyObject) -> None:
    """Feed the light map into the exporter's occlusion slot, on the second UV set."""
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    group = nodes.new("ShaderNodeGroup")
    group.node_tree = output_group()
    texture = nodes.new("ShaderNodeTexImage")
    texture.image = image
    uv = nodes.new("ShaderNodeUVMap")
    uv.uv_map = LIGHT_MAP_UV
    links.new(uv.outputs["UV"], texture.inputs["Vector"])
    links.new(texture.outputs["Color"], group.inputs["Occlusion"])


def render_environment(at: tuple[float, float, float], path: Path) -> None:
    """Render an equirectangular panorama from inside the room, as an HDR file."""
    scene = bpy.context.scene
    data = bpy.data.cameras.new("panorama")
    data.type = "PANO"
    data.panorama_type = "EQUIRECTANGULAR"
    camera = bpy.data.objects.new("panorama", data)
    scene.collection.objects.link(camera)
    camera.location = at
    camera.rotation_euler = PANORAMA_FACING
    scene.camera = camera
    scene.cycles.samples = ENVIRONMENT_SAMPLES
    scene.render.resolution_x, scene.render.resolution_y = ENVIRONMENT_SIZE
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "HDR"
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(camera)


def bake_materials(folder: Path) -> None:
    """Bake every procedural material in the scene to images, before the light map."""
    for obj in [o for o in bpy.data.objects if o.type == "MESH"]:
        material = obj.active_material
        if material is not None and any(
            n.type == "TEX_WAVE" for n in material.node_tree.nodes
        ):
            assets_bake.bake(obj, folder)
