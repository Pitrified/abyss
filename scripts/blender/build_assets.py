# /// script
# requires-python = "==3.13.*"
# dependencies = ["bpy==5.2.1"]
# ///
# pyright: reportMissingImports=false
# bpy is not in abyss's environment and ships no stubs; uv runs this with it.
"""Build glTF assets with Blender, headless, and render Cycles references.

Runs in its own environment, never abyss's: ``bpy`` 5.2.1 is built for Python
3.13 only, and abyss is 3.14. uv builds and caches that environment from the
metadata above. It cannot import abyss, so anything it needs from abyss arrives
as a JSON file (``scripts/compare_reference.py`` writes one).

    uv run --script scripts/blender/build_assets.py objects ~/data/models \
        --environment small_empty_room_1_1k.hdr
    uv run --script scripts/blender/build_assets.py reference view.json out.png

``objects`` writes ``test_objects.glb`` and its placement file: four parts, one
for each way a material can cross into glTF.

- **A wooden box**, its grain a procedural node graph, baked to images. Right
  when the rings run along its long side on the front and sides and arc on its
  top, pale wood with darker latewood, matte, with a thin highlight on each
  rounded edge.
- **A metal can**, a constant Principled metal with bevelled rims, exported as
  it is. Right when it mirrors the environment, blurred, and its rims catch light.
- **A glass sphere**, transmissive, exported with ``KHR_materials_transmission``.
  Right when it is see-through and turns what is behind it upside down.
- **A dark gloss sphere**, the cheap glass: opaque, read as glass by what it
  reflects. Right when it looks glazed, not plastic.

All stand on one floor plane at their real sizes, fronts to the viewer
(Blender's ``-Y``).
"""

import argparse
import json
from pathlib import Path
import tempfile

import assets_bake
import assets_export
import assets_material
import assets_mesh
import assets_render
import assets_room
import bpy

OBJECTS_NAME = "test_objects"

OBJECTS_PLACEMENT = {
    "position": [0.0, -0.47, -1.6],
    "quaternion": [0, 0, 0, 1],
    "scale": 1,
}
"""Screen frame: 1.6 m behind the panel and below it, where the phone's narrow
view from 30 cm, which looks mostly down from the camera at its top, frames all four."""


def add_test_parts() -> dict:
    """Add the four test parts, standing on ``z = 0`` around the origin.

    Returns:
        ``all`` four, and ``diffuse``: the two that take diffuse light, which a
        light map is for. Metal and glass take none.
    """
    wood = assets_mesh.box("wooden_box", (0.24, 0.16, 0.12), (-0.16, 0.0, 0.0))
    assets_mesh.finished(wood, assets_material.wood("wood"))

    metal = assets_mesh.cylinder("metal_can", 0.045, 0.16, (0.16, 0.0, 0.0))
    steel = assets_material.principled("brushed_nickel", "#c4bfb7", 0.35, metallic=1.0)
    assets_mesh.finished(metal, steel)

    glass = assets_mesh.sphere("glass_sphere", 0.06, (-0.12, 0.28, 0.0))
    clear = assets_material.principled("clear_glass", "#ffffff", 0.02, transmission=1.0)
    assets_mesh.finished(glass, clear, edge_m=0)

    gloss = assets_mesh.sphere("gloss_sphere", 0.06, (0.14, 0.28, 0.0))
    dark = assets_material.principled("dark_gloss", "#14181c", 0.05)
    assets_mesh.finished(gloss, dark, edge_m=0)
    return {"all": [wood, metal, glass, gloss], "diffuse": [wood, gloss]}


def build_objects(out: Path, environment: str | None) -> None:
    """Build, bake and export the four test parts, with their placement file.

    Args:
        out: The models folder.
        environment: An HDRI in that folder to light them by, or None for the
            page's generated room, which a Cycles reference cannot reproduce.
    """
    assets_mesh.empty_scene()
    assets_bake.use_gpu()
    wood = add_test_parts()["all"][0]
    out.mkdir(parents=True, exist_ok=True)
    glb = out / f"{OBJECTS_NAME}.glb"
    with tempfile.TemporaryDirectory() as folder:
        baked = assets_bake.bake(wood, Path(folder))
        assets_export.export_glb(glb)
    for line in assets_export.describe(glb, {baked.name}):
        print(line)
    placement = {"file": glb.name, **OBJECTS_PLACEMENT}
    if environment:
        placement["environment"] = environment
    (out / f"{OBJECTS_NAME}.json").write_text(json.dumps(placement) + "\n")


ROOM_NAME = "room"

ROOM_SCALES = (1.0, 0.5, 0.25)
"""The scale sweep: 1 is a keyhole onto the room at its real size; below 1 the
room shrinks about the panel's centre, which is the panel pretending to be a
window 1 / scale times larger, seen from 1 / scale times further away."""


def build_room(out: Path, hole_m: tuple[float, float]) -> None:
    """Build the room, bake its materials and light, export it, place it.

    Writes ``room.glb``, its environment ``room_environment.hdr``, one
    placement file per scale (``room.json`` at 1, ``room_s0.5.json`` and so
    on), and ``room.blend``: the scene before any bake, procedural materials,
    front wall and lamps included, which is what a Cycles reference renders.

    Args:
        out: The models folder.
        hole_m: The panel's width and height, metres: the front wall's hole.
    """
    assets_mesh.empty_scene()
    assets_bake.use_gpu()
    parts = add_test_parts()
    built = assets_room.build_room(hole_m, parts["all"])
    out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out / f"{ROOM_NAME}.blend"))
    glb = out / f"{ROOM_NAME}.glb"
    environment = out / f"{ROOM_NAME}_environment.hdr"
    with tempfile.TemporaryDirectory() as folder:
        assets_room.bake_materials(Path(folder))
        lit = built["lit"] + parts["diffuse"]
        intensity = assets_room.bake_light_map(lit, Path(folder))
        middle = (0.0, assets_room.ROOM_M[1] / 2, assets_room.PANEL_HEIGHT_M)
        assets_room.render_environment(middle, environment)
        for obj in built["unexported"]:
            bpy.data.objects.remove(obj)
        assets_export.export_glb(glb)
    baked = {m.name for m in bpy.data.materials if m.name.endswith("_baked")}
    for line in assets_export.describe(glb, baked):
        print(line)
    print(f"light map intensity {intensity:.4f}")
    for scale in ROOM_SCALES:
        placement = {
            "file": glb.name,
            "position": [0.0, -assets_room.PANEL_HEIGHT_M * scale, 0.0],
            "quaternion": [0, 0, 0, 1],
            "scale": scale,
            "environment": environment.name,
            "light_map": {"intensity": intensity},
        }
        name = ROOM_NAME if scale == 1 else f"{ROOM_NAME}_s{scale}"
        (out / f"{name}.json").write_text(json.dumps(placement) + "\n")


def main() -> None:
    """Run one command."""
    parser = argparse.ArgumentParser(description="Build glTF assets with Blender.")
    commands = parser.add_subparsers(dest="command", required=True)
    objects = commands.add_parser("objects", help="the four test parts as a GLB")
    objects.add_argument("out", type=Path, help="folder for the GLB and placement")
    objects.add_argument("--environment", help="HDRI in that folder to light by")
    room = commands.add_parser("room", help="the room, baked, as a GLB")
    room.add_argument("out", type=Path, help="folder for the GLB and placements")
    room.add_argument(
        "--hole",
        default="0.0714,0.1548",
        help="panel width,height in metres; the Pixel 7 Pro's by default",
    )
    reference = commands.add_parser("reference", help="a Cycles render of a view")
    reference.add_argument("view", type=Path, help="JSON written by abyss")
    reference.add_argument("out", type=Path, help="PNG to write")
    reference.add_argument("--samples", type=int, default=32)
    args = parser.parse_args()
    if args.command == "objects":
        build_objects(args.out.expanduser(), args.environment)
    elif args.command == "room":
        width, height = (float(v) for v in args.hole.split(","))
        build_room(args.out.expanduser(), (width, height))
    else:
        assets_render.render_reference(args.view, args.out, args.samples)


if __name__ == "__main__":
    main()
