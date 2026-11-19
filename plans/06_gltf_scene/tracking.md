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
- **One colour pipeline** (Q5): sRGB output and AgX on every page; readback tests compare through
  a numpy port of the same transform.
- A synthetic GLB for the headless test (Q6); models at `~/data/models/`, `/models/` (Q7); JPEG or
  WebP textures first (Q8); a Cycles reference at the page's frustum (Q9); the patterns go to
  `docs/guides/gltf_assets.md` (Q10). A public CC0 model first (Q1).

## Phases

| #  | Phase                                   | Plan                                           | Status  |
| -- | --------------------------------------- | ---------------------------------------------- | ------- |
| 1  | a glTF model in the page, rate tier     | [`01_page_gltf.md`](01_page_gltf.md)           | planned |
| 2  | Blender to GLB, three test objects      | [`02_blender_export.md`](02_blender_export.md) | planned |
| 3  | a scene behind the glass                | [`03_scene.md`](03_scene.md)                   | draft   |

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
