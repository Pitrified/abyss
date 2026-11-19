# implementation tracking

A glTF scene with physically based materials and real lighting in the phone page, drawn with
three.js through abyss's frustum, with assets built and baked in Blender headless.
Analysis, the patterns carried over from a Cycles project, and the open questions in
[`00_start.md`](00_start.md).

## Key decisions

- **three.js in the existing page**; a page loads a splat or a model.
- **Assets come from scripts**, outputs in `~/data/`, never hand-made binaries.
- **Blender is one script with uv inline metadata** (Q2), Python 3.13 and `bpy` 5.2.1, outside
  abyss's environment; abyss hands it data as JSON.
- **Everything is baked** (Q3, Q4): procedural materials and the light. The scenes are static, so
  the page has no real-time lights. The light bake is a light map under physically based
  materials, reflections from an environment map (Q11b), kept open to experiments with the
  alternatives.
- **A small room at real size** (Q12), its apparent size set by the placement's `scale`, swept on
  the Pixel; objects written fresh in abyss, generic sibling builders ported where better (Q13).
- **One colour pipeline** (Q5): sRGB output and AgX on every page; readback tests compare through
  a numpy port of the same transform.
- A synthetic GLB for the headless test (Q6); models at `~/data/models/`, `/models/` (Q7); JPEG or
  WebP textures first (Q8); a Cycles reference at the page's frustum (Q9); the patterns go to
  `docs/guides/gltf_assets.md` (Q10). A public CC0 model first (Q1).

## Phases

| #  | Phase                                   | Plan                                           | Status  |
| -- | --------------------------------------- | ---------------------------------------------- | ------- |
| 1  | a glTF model in the page, rate tier     | [`01_page_gltf.md`](01_page_gltf.md)           | in progress |
| 2  | Blender to GLB, three test objects      | [`02_blender_export.md`](02_blender_export.md) | in progress |
| 3  | a scene behind the glass                | [`03_scene.md`](03_scene.md)                   | in progress |

Status values: draft / planned / in progress / done / superseded / discarded.

Phases 1 and 2 are independent; 3 needs both.

## Log

Append-only. Newest at the bottom.

- 2026-11-19 : `feat/05_threejs_scene` merged into `main` (no fast-forward), and
  `feat/06_gltf_scene` cut from it. Bootstrapped the folder: the general material patterns and
  pitfalls of a sibling Blender project lifted into `00_start.md`, its content left out.
  Checked: three.js 0.186.1 ships `AgXToneMapping`; `GLTFLoader` is not vendored yet; bpy 5.2.1
  runs on Python 3.13 only, abyss on 3.14. Q1 to Q10 raised.
- 2026-11-19 : Q1 to Q10 answered and folded in. All as recommended except Q3 (bake everything,
  no shader fallback), Q4 (baked light, "the scenes are static, there is no dynamic lights") and
  Q5 (one pipeline, sRGB and AgX on every page, "as long as we are consistent").
  Phase 1 loses its directional light and gains the colour switch and an AgX port in numpy;
  phase 2's Blender script takes abyss's camera as JSON, since it cannot import abyss.
  Q11 raised: baked light is fixed but highlights move with the eye, so what the bake holds.
- 2026-11-19 : Q11 answered b, kept open: phase 3 builds a light map plus environment reflections
  first, and may compare the fully baked unlit form and AO-only on the same scene.
- 2026-11-19 : committed the folder (`8c6ba9d`). Phase 3 detailed and all three sub-plans
  reviewed. Claims checked:
  `GLTFLoader` 0.186.1 imports `BufferGeometryUtils.js` and `SkeletonUtils.js` (phase 1 named only
  the first); `RGBELoader` is a deprecated alias of `HDRLoader` since r180 (phase 1 corrected);
  three's AgX is in `three.module.js` as GLSL, so the numpy port has a source to follow.
  bpy 5.2.1's glTF exporter has `export_extras`, WebP, Draco and meshopt, but no switch to export
  every UV map, so the light map rides the occlusion slot first (phase 3).
  Found: three adds a light map and the environment's diffuse light together, which would count
  the scene's indirect light twice; phase 3 drops the environment's diffuse term where a light map
  is present. Q12 raised: what the scene is.
- 2026-11-19 : Q12 answered b, a small room, plus the question of pretending the panel is a
  bathroom-sized window. Assessed: scaling eye, panel and scene together about the panel centre
  changes no pixel, so a bigger pretend window is the placement's existing `scale` below 1, and no
  maths changes; the panel's viewing angle is what no scale changes. The room is modelled at real
  size and `scale` swept on the Pixel (phase 3). Q13 raised and answered a: objects written fresh,
  generic sibling builders ported where better, no dependency on the sibling repository.
- 2026-11-19 : committed (`c806ade`); **phase 1 started.** Reviewed first. Corrections:
  `/models/face_landmarker.task` already exists, so the `/models/` route serves the models folder
  with that one path matched first (a test pins it). Q5's "AgX on every page" is refined, not
  reopened: one pipeline means sRGB output everywhere and AgX on what is lit; display colours
  (the wireframe's palette, and splats, which Spark never tone maps) are not tone mapped, which is
  also what AgX is for. Found: with the old linear output, Spark converted splat colours to linear
  and nothing encoded them back, so **every splat was drawn too dark**; the pure 0/255 test colours
  could not show it. sRGB output fixes it.
- 2026-11-19 : **page path done, headless.** `GLTFLoader` and its two imports, `HDRLoader` and
  `RoomEnvironment` vendored; `/models/` serves `~/data/models/`; `loadPlacement(route, name)`
  shared by splats and models; `model=` loads a GLB or glTF, lit by the placement's HDRI through
  PMREM or by `RoomEnvironment`, no lights. `abyss.ui.tonemap` ports three's AgX and sRGB GLSL;
  `abyss.ui.model` writes a GLB of five unlit mid-tone octahedra by hand (no library). Read back in
  `make e2e` within 2 px of the Python projection, in the predicted colour within 4/255, for three
  eyes, first time. Broken on purpose, each fails all three: tone mapping off (the red marker came
  back 48, 56, 203 against 75, 89, 194 predicted), camera at the origin, model mirrored in x.
  Wireframe and splat readbacks unchanged. `make check` 334, `make e2e` 57.
- 2026-11-19 : public model: Poly Haven's CC0 "Arm Chair 01" (1k, 5,626 triangles, 0.8 MB) and the
  CC0 "Small Empty Room 1" HDRI (1.5 MB) in `~/data/models/`, sources in `SOURCES.md` there.
  Drawn headless on g7's Quadro (`--use-angle=vulkan`): textured, upright, front to the viewer,
  no rotation needed, so glTF's frame is the screen frame as planned. Placed by hand at real size
  3.5 m back with its floor 1.4 m below the eye: through the phone's 71 x 155 mm window from 30 cm
  the view mostly looks down from the camera at the top, and a 0.85 m chair needs about 3.5 m to
  fit across.
- 2026-11-19 : committed (`0fa6fb4`), `make serve` restarted for the Pixel. **Phase 2 started.**
  Reviewed first: the plan holds. Claim checked: bpy 5.2.1 from uv's cache in a `uv run --script`
  environment starts in 2.5 s and Cycles sees the Quadro through CUDA and OptiX.
- 2026-11-19 : **Cycles reference camera.** `abyss.render.reference_camera` turns the frustum for
  an eye into a Blender camera with lens shift. First draft off by up to 6 px on the shorter side:
  the output size is never exactly the panel's aspect, the page stretches the frustum over it, and
  Blender keeps square pixels. Fixed with Blender's pixel aspect; the unit test's pinhole follows
  `BKE_camera_params_compute_viewplane` and lands within 0.01 px of abyss's projection. Checked in
  Cycles itself: the five test markers land 0.6 to 0.9 px from Python's pixel for two eyes.
- 2026-11-19 : **Blender to GLB.** `scripts/blender/` (inline metadata: Python 3.13, `bpy==5.2.1`):
  meshes at real size with Bevel modifiers, sRGB-to-linear colours, a procedural wood (Wave rings
  around x, wandered roughness, bump), a bake to colour, roughness and normal images saved with
  `Image.save`, WebP export, and a read-back of the GLB that fails on a baked material without its
  texture. Four test parts in 4 s, 364 kB: wood baked; nickel and dark gloss as constants; glass
  with `KHR_materials_transmission` and `KHR_materials_ior`. The pip bpy ships without its Draco
  and meshopt libraries.
- 2026-11-19 : **found by the first comparison: the page drew the baked wood plain white.** The
  page's CSP had `connect-src 'self'`, and three's glTF loader fetches a GLB's embedded images
  through blob URLs; the texture failed with a console error only, which no test read. Fixed with
  `connect-src 'self' blob:` (blob URLs are the page's own memory, not a host). The test GLB gains
  a marker whose colour is only in an embedded PNG, and the model test now fails on any console
  error; with the old policy it fails, naming the blocked texture.
- 2026-11-19 : **page against Cycles**, `scripts/compare_reference.py`, test parts 1.6 m back:
  mean difference over the model's pixels about 11 of 255. The rest is the wood's fine grain
  (mipmaps against full-resolution sampling), the nickel's middle a little brighter in the page
  (three's prefiltered environment against traced reflections), and the glass: three's
  transmission refracts only what the page draws behind it, here the black clear colour, where
  Cycles refracts the HDRI. A room behind the glass changes that, so it is phase 3's to judge.
  `docs/guides/gltf_assets.md` written (Q10). `make check` 343, `make e2e` 57.
  Open for phase 2: the Pixel's cost of the transmissive sphere.
- 2026-11-19 : committed (`d253f49`). **Phase 3 started.** Reviewed first: the plan holds. Checked
  in three 0.186.1: the environment's diffuse light enters as `iblIrradiance`, inside
  `RE_IndirectSpecular_Physical`, and a light map's as `irradiance * BRDF_Lambert`; the patch
  removes the first line from `lights_fragment_maps`. Probed in bpy: an image on a "glTF Material
  Output" group's `Occlusion` socket, through a UV Map node, exports as `occlusionTexture` with
  `texCoord: 1` and its RGB intact; a panorama camera turned (pi/2, 0, -pi/2) matches three's
  equirectangular convention.
- 2026-11-19 : **light map in the page, test first.** `light_map.intensity` in a placement moves
  each occlusion texture to `lightMap` (sRGB, scaled) and drops the environment's diffuse term
  (`onBeforeCompile`, a named error if three's chunk changes). Test GLB: a quad, albedo 0.5, no
  specular (`KHR_materials_specular`), a uniform light map. The first prediction landed 6/255 from
  what the environment alone gave, too close to discriminate; at intensity pi it is 122 predicted,
  179 before the change, 122 after, 205 with the light counted twice.
- 2026-11-19 : **the room** (`scripts/blender/assets_room.py`, `build_assets.py room`): 3.2 by
  3.5 by 2.7 m, the panel a hole in a front wall that stands in front of the panel's plane (behind
  it, the hole's sides would show) and is not exported; window with a sky plane, ceiling and floor
  lamps for the bake only; wood floor, table and shelf baked, plaster, painted door and chair,
  books, rug, a floor lamp; the test parts on the table. One 2048 light map atlas over 57
  materials; metal, glass, sky and shade without. 69 meshes, 25,552 triangles, 2.4 MB with 13
  images, plus a 1.2 MB panorama. About 5 minutes on the Quadro, most of it the light map. At 256
  samples the walls were blotchy (Cycles does not denoise a bake); 1024 is clean.
- 2026-11-19 : **room against Cycles** rendering the `.blend` saved before any bake (procedural
  materials, real lamps). Through AgX on both sides: median cell luminance 1.15, the page a little
  cooler. Two experiments to explain it: environment specular off on light-mapped materials changed
  nothing to two decimals (matte surfaces); tone mapping off on both sides gave **median 1.02, 10th
  percentile 0.98, 90th 1.13**, mean difference about 7/255. So the light map and its pi are right
  and the 15% is Blender's AgX against three's. With the light counted twice: median 1.55.
  Tolerance set from that: without tone mapping, median within 5% and the middle 80% of cells
  within 15%. `--linear` (page `tonemap=off`, Blender `Standard`) and `--blend` made permanent in
  `compare_reference.py`. The residue: room-centre reflections on the nickel can and spheres,
  thin book edges (light map texels), the wood's finest grain.
- 2026-11-19 : scale sweep placements written (`room.json`, `room_s0.5.json`, `room_s0.25.json`),
  each scaled about the panel's centre. Headless on the GPU at 1 and 0.25: a keyhole onto the table
  and shelf, and a smaller room with more of it in view. Docs: `ui_harness.md` (light maps,
  `tonemap=off`), `gltf_assets.md` (the room and its light map), `phone_runbook.md` section 7.
  `make check` 343, `make e2e` 58. Open: the Pixel for phases 1 to 3 (rates, the glass, the scale
  judgement), and the optional Q11a and Q11c comparison forms.
