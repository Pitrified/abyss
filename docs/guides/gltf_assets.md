# glTF assets

How to build a model for the page with Blender, headless, and check it against a Cycles render of
the same view. The page side (`model=`, placement files, the colour pipeline) is in
[`ui_harness.md`](ui_harness.md), "Models" and "Colour".

## Commands

```bash
# the four test parts, baked and exported, with their placement file
uv run --script scripts/blender/build_assets.py objects ~/data/models --environment small_empty_room_1_1k.hdr

# the page's frame and a Cycles render of the same view, side by side, in build/reference/
uv run --no-sync python scripts/compare_reference.py test_objects

# the Cycles camera checked on the test markers: every marker within a pixel of Python's
uv run --no-sync python scripts/compare_reference.py test_markers --markers --screen g7_internal --size 1280x718

# the room: built, baked (about 5 minutes on g7's GPU), placed at three scales
uv run --script scripts/blender/build_assets.py room ~/data/models

# the room's light against Cycles rendering the scene itself, without tone mapping, region by region
uv run --no-sync python scripts/compare_reference.py room --blend --linear --samples 128
```

`scripts/blender/` runs in its own environment. `bpy` 5.2.1 is built for Python 3.13 only and abyss
is 3.14, so `build_assets.py` carries uv inline metadata and `uv run --script` builds and caches
that environment; nothing is installed into abyss's or the system's. The Blender script cannot
import abyss, so what it needs from abyss arrives as a JSON file: `compare_reference.py` writes the
camera and the placement, already in Blender's axes, and the Blender script only reads them.
Cycles sees g7's Quadro through CUDA and OptiX, and bakes and renders on it. Building the test parts
takes about 4 s, a reference render at 32 samples a few seconds more.

## What crosses into glTF

| Blender | glTF / three.js |
| --- | --- |
| Principled base colour, roughness, metallic, constants | core `pbrMetallicRoughness` |
| Transmission and IOR | `KHR_materials_transmission`, `KHR_materials_ior` |
| Image textures on Principled inputs | `baseColorTexture`, `metallicRoughnessTexture`, `normalTexture` |
| Bevel modifier | real geometry, applied on export |
| AgX view transform | `AgXToneMapping`, a separate implementation |
| Anything procedural: noise, wave, Voronoi, brick, a Bevel shader node | **dropped, without a warning** |

So every procedural material is baked (`scripts/blender/assets_bake.py`): the part gets a UV map,
Cycles renders the node graph into colour, roughness and tangent-space normal images, and the part
then wears a material made of those images. `assets_export.describe` reads the written GLB back and
raises if a baked material came out without its base colour texture, since the exporter will not
say so.

Baking costs memory and resolution. A 1024 map is 4 MB on the GPU, more with mipmaps, whatever its
file size; the detail stops at the map's resolution.

The GLB embeds its images as WebP (`EXT_texture_webp`, which the file then requires). The pip
`bpy` ships without its Draco and meshopt libraries, so geometry compression is not available from
it.

## Colour

- **Two colour paths.** A hex is chosen on a screen and is display-referred; a shader input is
  scene-linear. Every hex goes through the sRGB-to-linear conversion (`assets_material.linear`)
  before it reaches a Principled input, or the colour renders pale. A glTF `baseColorFactor` is
  linear; a `baseColorTexture` is sRGB.
- **Write baked images with `Image.save`.** `save_render` passes them through the scene's view
  transform, AgX by default, and greys every colour.
- **AgX on both sides is two implementations.** Blender's and three.js's agree closely, not exactly.
- **Choose colours under the scene's own light.** A daylit interior has measured about two stops
  darker than the same finishes under a studio key and fill; a colour picked under the studio light
  looks heavier in the room.

## Surfaces

- **Roughness is most of what tells materials apart**, and almost everything indoors is matte:
  0.45 to 0.6 for wood, fabric, plaster. A surface that is too shiny invents creases in itself;
  check roughness before suspecting the mesh.
- **One roughness over a large surface looks computed.** Above about 0.25, wander it by about 0.06
  over patches about a metre across; below that a surface is meant to be a mirror and the wander
  reads as dirt. The baked wood does this.
- **A knife edge looks computed.** A real edge catches a thin highlight. About 1.5 mm of Bevel
  modifier, 3 segments, limited by angle, with hardened normals, on smooth shading with edges
  sharper than 30 degrees kept hard (`assets_mesh.finished`).
- **Two faces in one plane flicker; two overlapping solids render as one.** Butt parts or sink one
  a millimetre into the other. WebGL's depth buffer is coarser than Cycles', so this is worse in
  the page.
- **A figure narrower than a pixel at viewing distance aliases and crawls as the camera moves**,
  and the page's camera moves every frame. Keep figures a few pixels wide, joints soft, mipmaps on.
- **Build parts at their real size, scale applied**, so a procedural figure in object coordinates
  has one scale on every part.
- **A surface figure (a tile grid, a photograph) needs projecting per plane**: drawn in the three
  axis planes and blended by the normal's components raised to a high power, about 8, so a face
  square to an axis is one plane and a slightly turned face blends instead of showing a seam.
- **Break a tiled photograph's repetition per tile**: a random window of the image, a random
  quarter turn for a square or independent mirrors for a rectangle, from a hash of the tile so it
  is stable. Variation between tiles weighted toward one tone; an even split reads as a
  chequerboard.
- **A photograph carries its photographer's light**, which the scene then lights again; dividing
  it by a blurred copy of itself flattens it.
- **Glass.** Transmissive glass refracts only what the page draws behind it; with nothing behind
  it, it refracts the clear colour and reads as dark, where Cycles refracts the environment. A dark,
  low-roughness opaque surface reads as glass by its reflections, at no extra cost.

## Lights

The page has no lights: a scene's light is baked into its textures, and an environment map gives
the reflections. In Blender, for a bake:

- Area lamps are in total watts; a few hundred at 2 to 3 m clips everything to white, tens of
  watts is the range.
- A room with no light source renders black, not dim, with nothing in the log to say why. A blank
  frame is almost always the camera or a missing world, not the geometry.

## A room and its light map

`scripts/blender/assets_room.py` builds a room at its real size around the panel: the panel is a
hole in the front wall, Blender's `y = 0` is the panel's plane and the room runs back along `+y`.
The front wall stands in front of that plane, so the sides of its hole never enter the view; it is
there for the bake and the Cycles reference, and is not exported. The lamps light the bake and are
not exported either; the sky plane outside the window and the lamp shade are, since they are seen.

The light is baked into one light map for the whole room:

1. Every procedural material is baked to images first, on the first UV set.
2. Every surface that takes diffuse light gets a second UV set, `lightmap`, packed into one 2048
   atlas across all of them (`lightmap_pack`, one atlas). Metal and glass take no diffuse light and
   get none; they light themselves from the environment map.
3. Cycles bakes the `DIFFUSE` pass with direct and indirect light and without the surface colour,
   into a float image, at 1024 samples. Cycles does not denoise a bake: at 256 the walls were
   blotchy.
4. The image is scaled by its 99.9th percentile into range, sRGB encoded, and saved as 8 bits.
5. Each material feeds it to the exporter's occlusion slot, through a node group named
   `glTF Material Output` with an `Occlusion` input, on the `lightmap` UV set; it exports as
   `occlusionTexture` with `texCoord: 1`, its RGB intact.
6. The placement file carries `light_map.intensity`: the percentile times pi. Cycles' diffuse light
   pass is irradiance over pi, and three's light map is irradiance.

The environment map is a Cycles panorama from the middle of the room, written as Radiance `.hdr`.
A panorama camera turned `(pi/2, 0, -pi/2)` puts Blender `+X` at the image centre and `+Y` at its
first quarter, which is three's equirectangular convention, so reflections line up. One map for the
whole room is right at its middle and approximate elsewhere; a metal object far from the middle
reflects the room from the wrong place.

Against Cycles rendering the scene itself, without tone mapping, the page's luminance is within 2%
in the median cell and the middle 80% of cells within 0.98 to 1.13; with the light counted twice,
the median goes to 1.55 even through AgX. With AgX on both sides the page is about 15% brighter and
a little cooler: Blender's AgX and three's are separate implementations. Compare light with
`--linear`, and judge the look on the device.

A room shrunk about the panel's centre is the panel pretending to be a larger window seen from
further away; it changes no pixel of the maths, only the placement's `scale` and its position,
which shrink together. `room_s0.5.json` and `room_s0.25.json` are written beside `room.json`.

## Blender as a script

- `bpy` has no type stubs: a `type BpyObject = Any` alias, not `object`.
- Aim a camera or a light with `direction.to_track_quat("-Z", "Y")`; a hand-derived yaw and pitch
  do not match Blender's convention.
- `bpy.ops.mesh.primitive_*_add` links the new object already; building through `bpy.data` does not.
- Two Python wrappers of one Blender node are not `is` each other; compare by name.
- A glTF imported from a specular-glossiness source arrives with an IOR of 1000, which washes every
  colour toward grey; set it back to 1.45 before exporting.
- Boolean cutter objects render unless hidden from render.
- Blender is `+Z` up and glTF `+Y` up; the importer and exporter map glTF `(x, y, z)` to Blender
  `(x, -z, y)`. A model's front, the side the viewer sees, is Blender's `-Y`.

## The Cycles reference

A Cycles camera with lens shift is an off-axis projection: unrotated at the eye, looking into the
panel, with the panel's rectangle as its image (`abyss.render.reference_camera`). Blender's `AUTO`
sensor fit spans the image's larger side and lens shift is in units of that side. An output size is
rarely exactly the panel's aspect; the page stretches the frustum over it, and the reference does
the same with Blender's pixel aspect. Checked on the five test markers, each lands within a pixel
of Python's projection, for eyes on and off axis.

The reference is lit by the placement's HDRI only, as the page is, and its film is transparent;
`compare_reference.py` puts it over the page's background colour and reports the mean difference
over the model's pixels.

## How an asset gets built

- **Say what right looks like first.** List what must read correctly before the first render; the
  list is the stop condition for a loop nobody is watching. `build_assets.py`'s docstring holds the
  test parts' list.
- **Build it when the dimensions exist, download it when the shape is the thing.** A downloaded
  mesh comes with a licence and a script that regenerates the asset from the download, so the file
  is an output, never something made once by hand in a GUI. `~/data/models/SOURCES.md` records
  where each downloaded file came from.
- **Draft the whole object before the first render**, then fix shape at draft settings, then
  material at final settings. Change one class of thing per pass.
- **Look at the reference every pass**, and at one object alone on a plain ground before it goes
  into a scene. Cycles at 32 samples and 800x600 answers every early question.
