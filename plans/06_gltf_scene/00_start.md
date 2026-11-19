---
status: in progress
priority: 0
description: |
  A glTF scene with physically based materials and real lighting in the phone page, drawn with
  three.js through abyss's frustum. Assets are built and baked in Blender headless, carrying over
  the material patterns and pitfalls of an earlier Cycles project.
---

# glTF scene - authored objects with real materials

The next renderer after the splats, picked 2026-11-19.
The ranking in [`../02_scene_rendering/01_research_renderers.md`](../02_scene_rendering/01_research_renderers.md)
put "three.js with a glTF scene and real lighting" first for the phone port and third for beauty,
behind a splat and a native engine.
`05_threejs_scene` closed with splats working on the Pixel; this folder is the authored half of the same page.

The user's framing: plan the glTF route properly, and lift the general patterns and pitfalls from
a sibling Blender project, leaving its personal content out.

## Current state

- The page draws with three.js 0.186.1, through an import map, with the camera at the eye and the
  projection holding only the frustum (`05_threejs_scene`, Q1). A splat loads from `/splats/<name>`
  with a placement file beside it (`position`, `quaternion` x y z w, `scale`).
- The renderer writes **linear output with no tone mapping**
  (`renderer.outputColorSpace = THREE.LinearSRGBColorSpace` in `ui/phone_web/js/scene.js`),
  so the wireframe's BGR colours read back as written. A lit PBR scene needs sRGB output and a tone
  mapper, and that must not break the readback tests. See Q5.
- `three.core.js` 0.186.1 already holds `AgXToneMapping` and `NeutralToneMapping`.
  `GLTFLoader` is not vendored: only `build/three.module.js`, `build/three.core.js` and one
  postprocessing file are extracted. Its own imports are to be checked when vendoring.
- Serving: `/splats/` maps to `AbyssPaths.splats_fol` (`~/data/splats/`) through `send_inside`.
- The Pixel draws 500k splats at about 15 fps and 1.5M at about 10 fps with tracking running; a
  glTF scene of a few hundred thousand triangles should sit well above that, but transmission,
  shadows and large textures are the known mobile costs.
- Fetching from g7 over Tailscale's relay measured 70 to 140 kB/s; `direct` is fast.
  Asset size matters only on the relay.
- The sibling project runs Blender as the pip module `bpy` 5.2.1, on Python 3.13, in its own uv
  environment on this box. abyss is Python 3.14, so bpy cannot enter abyss's environment. See Q2.

## What carries over from a Cycles material pipeline

The sibling project renders interiors in Blender Cycles from a palette of named finishes:
a colour, a roughness, optionally metallic, emission, transmission, and at most one procedural
figure (wood grain in three cuts, stone, terrazzo speckle, tiles, leather) or a photograph.
Its modelled objects are built by `bpy` scripts with plain Principled BSDF materials and real
bevel modifiers. What follows is the general part, as it applies to glTF and three.js.
Its content (the building, its rooms, product choices) stays there.

### Translates directly

| Blender | glTF / three.js |
| --- | --- |
| Principled base colour, roughness, metallic | core `pbrMetallicRoughness` |
| emission | `emissiveFactor` plus `KHR_materials_emissive_strength` |
| transmission and IOR | `KHR_materials_transmission`, `KHR_materials_ior`, as `MeshPhysicalMaterial` |
| image textures on Principled inputs | `baseColorTexture`, `metallicRoughnessTexture`, `normalTexture` |
| mesh geometry, bevel modifiers applied | exported mesh |
| AgX view transform | `renderer.toneMapping = THREE.AgXToneMapping` |
| sun lamp | `DirectionalLight` with a shadow map |
| area lamp | `RectAreaLight` (no shadows) or baked |
| physical sky | three.js `Sky`, or an HDRI as the environment map |

**Blender's glTF exporter drops procedural node graphs silently.** Only Principled inputs that are
constants or image textures survive. Every procedural figure (noise, Voronoi, wave, brick) has to
be baked to images or rewritten as a three.js shader (Q3).
The same goes for a Bevel *shader node*: it is shading only, so it becomes a normal map or, better,
a Bevel *modifier* applied to the mesh.

### Does not translate

- **Path-traced global illumination**, which is most of what makes a Cycles interior read as real.
  Real time approximates it with an environment map plus baked light or ambient occlusion (Q4).
- **Glass that passes sun shadows.** A path tracer stops shadow rays at refractive glass, and the
  fix there was a Transparent BSDF on shadow rays only. There is no equivalent; in three.js a
  transmissive object casts an opaque shadow or none.

### Colour

- **Two colour paths.** A colour typed as a hex is display-referred; a shader factor is
  scene-linear. A glTF `baseColorFactor` is linear, a `baseColorTexture` is sRGB-encoded. A hex put
  into a factor without undoing the sRGB curve renders pale; that mistake once rendered oak as grey.
- **The view transform follows the purpose.** AgX for a lit scene, so a strong highlight rolls off
  instead of clipping to a hard-edged white hole. The identity transform for a colour check, where
  the pixel has to equal the input.
- **A texture saved through a render path is greyed by the view transform.** In Blender,
  `image.save_render` writes through AgX; set the view transform to `Standard` before saving a
  baked map.
- **Pick colours under the scene's own light.** A daylit interior measured about two stops darker
  than the same finishes under a studio key and fill, with the ratios between colours preserved.
  A colour chosen under the studio rig looks heavier in the scene.

### Surfaces

- **Roughness is most of what tells materials apart**, and almost everything indoors is matte:
  about 0.5 to 0.6 for wood, plaster, leather that is not shiny. A surface that is too shiny invents
  creases in itself. Check roughness before suspecting the mesh.
- **One roughness over a large surface reads as computer-clean.** Above a roughness of about 0.25,
  wander it by about 0.06 over patches about a metre across. Below that floor a surface is meant to
  be a near-mirror (chrome, glass) and the same wander reads as dirt.
- **A knife edge reads as computed.** A real edge catches a thin highlight, which is how the eye
  reads thickness. About 1.5 mm of rounding: a Bevel modifier, 3 segments, limited by angle, with
  hardened normals, on a mesh shaded smooth with sharp edges marked above 30 degrees.
- **Two faces in one plane flicker; two overlapping solids render as one.** Butt parts together or
  sink one a millimetre into the other. WebGL's depth buffer is coarser than Cycles', so this is
  worse here.
- **A figure under a few pixels wide at viewing distance averages away, and a sharp one narrower
  than a pixel aliases and crawls as the camera moves.** abyss's camera moves every frame, so the
  crawl is the bigger risk: soft grout joints, mipmaps, anisotropic filtering.
- **Procedural figures driven by world position keep one scale everywhere**, across boxes scaled
  differently and through corners. Baking breaks that unless every object is unwrapped at one texel
  density. A three.js shader driven by world position keeps it.
- **A surface figure (tile grid, photograph) needs per-plane projection.** Draw it in the three
  axis planes and blend by the normal's components raised to a high power (8), so a face square to
  an axis is one plane and a slightly turned face blends instead of showing a seam.
- **Repetition in a tiled photograph is broken per tile**: a random window of the image, a random
  quarter turn for a square or independent mirrors for a rectangle, drawn from a hash of the tile so
  it is stable across frames. Two-tone variation between tiles is weighted toward one tone; an even
  split reads as a chequerboard.
- **A photograph carries its photographer's light**, which the scene then lights again.
  Dividing the image by a blurred copy of itself flattens it.
- **Glass in a cheap renderer is opaque.** A dark, low-roughness surface reads as glass by what it
  reflects. Transmission costs an extra pass in three.js, which matters on the phone.
- **An emissive surface lights nothing in a rasteriser.** A lamp needs a light beside its
  emissive shade.

### Lights

- **Area lamps are specified in total watts.** A few hundred at 2 to 3 m clips every surface to
  white; tens of watts is the range.
- **A room with no light source renders black, not dim**, with nothing in the log to say why.
  A blank frame is almost always the camera or a missing world, not the geometry.

### Blender as a script

- Aim a camera or a light with `direction.to_track_quat("-Z", "Y")`; a hand-derived yaw and pitch
  do not match Blender's convention.
- `bpy.ops.mesh.primitive_*_add` links the object already; building through `bpy.data` does not.
- Two Python wrappers of one Blender node are not `is` each other; compare by name.
- `bpy` has no type stubs: a type alias for `Any` and a file-level pyright suppression for
  attribute access, not `object`.
- A glTF imported from a specular-glossiness source comes in with an IOR of 1000, which washes
  every colour toward grey. Set it back to 1.45 before exporting.
- Boolean cutter objects render unless hidden from render.
- Cycles at 32 samples and 800x600 is about 30 s for one object on g4, and answers every early
  question; 96 samples at 1600x1200 is about 4 minutes.

### How an asset gets built

- **Say what right looks like first.** List the things that must read correctly before the first
  render; that list is the stop condition for a loop nobody is watching.
- **Build it when the dimensions exist, download it when the shape is the thing.** A downloaded
  mesh comes with a licence the user accepts and a script that regenerates the asset from the
  download, so the binary is an output, never something made once by hand in a GUI.
- **Draft the whole object before the first render**, then fix shape at draft settings, then
  material at final settings. Change one class of thing per pass.
- **A probe** shows one object alone on a plain ground, lit and framed the way the scene will be,
  with a reference photograph beside it.

## Decisions

- **three.js in the existing page**, as in `05_threejs_scene`. The splat path stays; a page loads a
  splat or a model.
- **glTF is metric and y-up, which is the screen frame's convention**: y up, and an asset's front
  faces +z, toward the viewer. A placement is then mostly a translation behind the panel at scale 1.
  To be checked on the first model.
- **Assets are generated by scripts**, never kept as hand-made binaries; the scripts are in the
  repo, the outputs in `~/data/`, like the splats.
- **Blender runs as one script with uv inline metadata** (Q2): Python 3.13 and `bpy` 5.2.1 pinned in
  the file, its own cached environment, nothing in abyss's environment or on the system.
- **Everything procedural is baked** (Q3), and **so is the light** (Q4): the scenes are static, so
  the page has no real-time lights, only baked textures and an environment map.
- **One colour pipeline** (Q5): sRGB output on every page, AgX on everything lit. Display colours
  (the wireframe's palette, a splat) are not tone mapped, so a colour the scene names reaches the
  canvas unchanged; Spark never tone maps anyway. Refined in phase 1, see its log line.
- A synthetic GLB written by Python for the headless test (Q6); models in `~/data/models/` at
  `/models/` (Q7); JPEG or WebP textures, KTX2 only if size or memory forces it (Q8); a Cycles
  render at the page's own frustum as the reference (Q9); the patterns go to
  `docs/guides/gltf_assets.md` (Q10).

## Open questions

Numbering is local to this folder.

- Q1: **First content.** Phase 1 proves the page path; it needs a model that is known to be right.
  - a. A CC0 model and HDRI from Poly Haven: real PBR textures, glTF ready, licence clear.
  - b. Our own object from Blender straight away.
  - Recommended: a, because a failure then points at the page, not at the export.
  - ANS: a, as recommended (user, 2026-11-19).
- Q2: **Where does Blender run?** bpy 5.2.1 needs Python 3.13; abyss is 3.14.
  - a. A script in abyss's `scripts/` with uv inline metadata (`requires-python`, `bpy==5.2.1`),
    run with `uv run --script` into its own cached environment. Nothing installed system-wide.
  - b. Its own uv project outside abyss, called by a script in abyss, as gsplat is.
  - c. The Blender application, a system install with a box-level note.
  - Recommended: a, because it is one file, pinned, and touches neither abyss's environment nor the system.
  - ANS: a, "keep it clean and neat" (user, 2026-11-19).
- Q3: **Procedural materials.**
  - a. Bake in Blender: colour, roughness and normal to images per object, then export.
    Exact match to Cycles, more texture memory, and every object needs UVs.
  - b. Rewrite the figures as three.js shaders driven by world position. Small, scale-consistent,
    but the noise differs from Blender's, so the look does not match exactly.
  - c. a first; b only for a figure that baking handles badly.
  - Recommended: c.
  - ANS: a, bake (user, 2026-11-19). Shaders are not a fallback in this feature.
    The trade, as discussed: a bake costs memory (a 2048 map is about 21 MB on the GPU with mipmaps,
    whatever its JPEG size) and resolution; a shader costs GPU time on every pixel it covers, every frame,
    on a GPU the face landmarker shares.
- Q4: **Lighting.**
  - a. Real time only: an environment map (HDRI through PMREM) and one directional light with shadows.
  - b. Baked: Cycles bakes light or ambient occlusion into a second UV set, used as `lightMap` or `aoMap`.
  - c. a in phase 1; b in phase 3 if a reads flat beside the Cycles reference.
  - Recommended: c.
  - ANS: b, "the scenes are static, there is no dynamic lights" (user, 2026-11-19).
    So no real-time lights at all. How the bake meets the eye's moving highlights is Q11.
- Q5: **Colour output.** The wireframe readback needs linear output and no tone mapping; a lit
  scene needs sRGB output and AgX.
  - a. Per scene: a page with `model=` sets sRGB and AgX, the wireframe and splat pages keep theirs.
    The synthetic model test uses unlit materials and checks the colour through the known curve.
  - b. Switch everything to sRGB and AgX and rewrite the readback tests.
  - Recommended: a, because the existing checks stay as they are.
  - ANS: b, "whatever as long as we are consistent" (user, 2026-11-19): one colour pipeline,
    sRGB output and AgX on every page, and the readback tests compare through the same curve.
- Q6: **Headless test.**
  - a. A synthetic GLB written by Python at test time (hand-written JSON and binary buffer, no new
    dependency): small unlit markers at known screen-frame points, read back at Python-projected
    pixels, the way the splat test does. Fails on a mirror, a flip, or a wrong placement.
  - b. A Blender-written GLB checked in as a fixture.
  - Recommended: a, because it needs neither Blender in the test run nor a binary in the repo.
  - ANS: a, as recommended (user, 2026-11-19).
- Q7: **Where models live.**
  - a. `~/data/models/`, an `AbyssPaths` entry, served at `/models/` with a placement file beside
    each model, the splat route's handler shared.
  - b. In `~/data/splats/` beside the splats.
  - Recommended: a.
  - ANS: a, as recommended (user, 2026-11-19).
- Q8: **Asset size.**
  - a. Textures at 1024 or 2048, JPEG or WebP, no further compression until the relay hurts.
  - b. KTX2 textures and meshopt geometry from the start (two more decoders to vendor).
  - Recommended: a; KTX2 is the step if a model takes a minute over the relay or the Pixel runs out of memory.
  - ANS: a, as recommended (user, 2026-11-19).
- Q9: **The Cycles reference.** abyss knows the exact off-axis frustum for an eye; Cycles takes
  the same view as a camera with lens shift. Rendering one view in both and putting them side by
  side measures what real time loses.
  - a. Yes, in phase 2: one fixed eye, Cycles at draft settings beside the page's frame.
  - b. No; judge on the phone only.
  - Recommended: a, because it is the probe of the sibling project with the camera matched for free.
  - ANS: a, as recommended (user, 2026-11-19).
- Q10: **Where the patterns above end up.** Plans are a diary; the as-is belongs in `docs/`.
  - a. `docs/guides/gltf_assets.md`, written in phase 2 from this section and whatever the phase adds.
  - b. Leave them here.
  - Recommended: a.
  - ANS: a, as recommended (user, 2026-11-19).

Batch 2, raised 2026-11-19 while folding in Q4.

- Q11: **What a bake holds.** Baked light is fixed to the surface, but a highlight is not: it
  moves when the eye moves, and the eye moving is the whole of abyss. Diffuse light and shadow do not
  depend on the eye, so they bake correctly; reflections and highlights do.
  - a. Bake everything, light and reflections, into one colour image per object, drawn unlit.
    The cheapest page, but every highlight is painted on and stays put as the head moves, which
    reads as a picture of shine rather than shine.
  - b. Bake the diffuse light and shadow into a light map (a second UV set, `lightMap` in three.js),
    keep the materials physically based, and take reflections from an environment map rendered
    from the scene's own centre. Highlights move with the eye; the cost is one more texture per
    object and the physically based shading the page already pays for a glTF model.
  - c. b, but ambient occlusion only instead of a full light map: contact shadows, with all other
    light from the environment map. Lighter, flatter.
  - Recommended: b, because moving highlights are part of what the head-coupled view is for, and a
    light map is the standard real-time form of what Cycles computes.
  - ANS: b for now, "but we keep it open to be evaluated, maybe we will do experiments with the
    other options" (user, 2026-11-19). Phase 3 builds b first; a and c are experiments it may run
    on the same scene for comparison.

Batch 3, raised 2026-11-19 while detailing phase 3.

- Q12: **What is the scene?** The panel is a window 71.4 by 154.8 mm (the `pixel7pro` screen config), seen from 15 to 40 cm.
  Depth reads from things at different distances behind it moving against each other as the head
  moves, and from surfaces that recede.
  - a. A niche: an open-fronted box behind the panel, about half a metre to a metre deep, with
    walls, a shelf or two, phase 2's three objects and a few more built the same way. Closed, so
    the bake has bounded light and the receding walls carry the depth. The least modelling.
  - b. A small room seen through the window, a few metres deep, lit by its own window or a lamp.
    More "wow", several times the modelling and texture memory.
  - c. A CC0 interior downloaded and re-baked by the script. Least modelling of the three for the
    most scene, but the materials are someone else's and are not what phase 2 builds.
  - Recommended: a, because it tests every part of the pipeline at the smallest size; b is the
    next scene once a works.
  - ANS: b, a small room (user, 2026-11-19), in two parts.
    First, "the window does not have the real size of a pixel 7 screen. we pretend is as big as a
    bathroom window?", with the project's original idea of a 40 inch TV behind it. Assessed: doable,
    and it changes none of the maths. The screen frame's origin is the panel centre, and scaling
    eye, panel and scene together by k about it leaves every ray, so every pixel, unchanged.
    "The panel is a k times bigger window seen from k times further" is therefore exactly the scene
    at scale 1/k behind the real panel, which is the placement's existing `scale`. What no scale
    changes is the angle the panel covers: about 16 by 34 degrees at 25 cm on the phone, about 72
    by 45 for a 40 inch TV at 60 cm. On the phone the choice is a keyhole (scale 1, a real-size
    room behind a phone-sized hole, looked around by moving the head) or a dollhouse (scale 1/k,
    the whole room in view, at the risk of reading as a miniature, which `05_threejs_scene` saw).
    Widening the view without scaling the eye is the one form that breaks the window, and is not
    done. So the room is modelled at real size and `scale` is swept on the Pixel.
    Second, the objects: "we can lift some objects from house or just create a room with standard
    elements inside as we tweak the methodology". See Q13.
- Q13: **Where the room's objects come from.** The sibling project's generic builders (table,
  chair, bed, sofa, books, plant) import only its mesh helpers (`builders/common.py`, about 460
  lines) and `bpy`; its branded ones model recognisable products.
  - a. Generic elements written fresh in abyss's Blender script (walls, floor, window, door,
    table, chair, shelf with books, lamp), and a sibling builder ported, adapted and given a
    generic name, when it is clearly better than what would be written. No dependency on the
    sibling repository, and no branded products.
  - b. abyss's script imports the sibling project's builders from its checkout.
  - Recommended: a, because the sibling repository is personal and on its own environment and layout.
  - ANS: a (user, 2026-11-19, "ok" to the proposal).

## Phases

The plan of record is [`tracking.md`](tracking.md):

1. A glTF model in the page: loader, route, placement, one colour pipeline, environment map,
   headless test, a public model on the Pixel with its rate tier.
2. Blender to GLB: a script, three test objects (procedural wood, brushed metal, glass), material
   baking, the Cycles reference, the guide.
3. A scene behind the glass: composed, its light baked (Q11), with depth, on the Pixel.
