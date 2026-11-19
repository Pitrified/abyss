# /// script
# requires-python = "==3.13.*"
# dependencies = ["bpy==5.2.1"]
# ///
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

OBJECTS_NAME = "test_objects"

OBJECTS_PLACEMENT = {
    "position": [0.0, -0.47, -1.6],
    "quaternion": [0, 0, 0, 1],
    "scale": 1,
}
"""Screen frame: 1.6 m behind the panel and below it, where the phone's narrow
view from 30 cm, which looks mostly down from the camera at its top, frames all four."""


def build_objects(out: Path, environment: str | None) -> None:
    """Build, bake and export the four test parts, with their placement file.

    Args:
        out: The models folder.
        environment: An HDRI in that folder to light them by, or None for the
            page's generated room, which a Cycles reference cannot reproduce.
    """
    assets_mesh.empty_scene()
    assets_bake.use_gpu()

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


def main() -> None:
    """Run one command."""
    parser = argparse.ArgumentParser(description="Build glTF assets with Blender.")
    commands = parser.add_subparsers(dest="command", required=True)
    objects = commands.add_parser("objects", help="the four test parts as a GLB")
    objects.add_argument("out", type=Path, help="folder for the GLB and placement")
    objects.add_argument("--environment", help="HDRI in that folder to light by")
    reference = commands.add_parser("reference", help="a Cycles render of a view")
    reference.add_argument("view", type=Path, help="JSON written by abyss")
    reference.add_argument("out", type=Path, help="PNG to write")
    reference.add_argument("--samples", type=int, default=32)
    args = parser.parse_args()
    if args.command == "objects":
        build_objects(args.out.expanduser(), args.environment)
    else:
        assets_render.render_reference(args.view, args.out, args.samples)


if __name__ == "__main__":
    main()
