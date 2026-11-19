---
status: in progress
---

# Phase 1 - a glTF model in the page, rate tier

## Overview

The page path for glTF, proved on a model that is known to be right, before any of our own assets
exist. Also moves every page to one colour pipeline. Independent of phase 2.
Context: [`00_start.md`](00_start.md) Q1, Q4, Q5, Q6, Q7, Q8.

## Goals

1. `GLTFLoader` vendored, and a `model=<name>` page parameter that loads `/models/<name>.json`
   and the GLB it names, placed in the screen frame.
2. One colour pipeline on every page (Q5): sRGB output, and AgX tone mapping on what is lit.
   Display colours (the wireframe's palette, splats) are not tone mapped, so the existing
   readbacks hold as they are; the model readback compares through a numpy port of AgX.
3. A model lit by an environment map only, no real-time lights (Q4).
4. A synthetic GLB checked headless at Python-projected pixels.
5. A public CC0 model on the Pixel, with its rate tier, tracking running.

## Plan

- **Vendor.** `examples/jsm/loaders/GLTFLoader.js` and the two files it imports,
  `utils/BufferGeometryUtils.js` and `utils/SkeletonUtils.js`, and `loaders/HDRLoader.js` for the
  HDRI (it imports only `three`; `RGBELoader` is a deprecated alias since r180), added to the three
  entry in `ui/vendor.toml`. Checked against 0.186.1 on unpkg, 2026-11-19.
- **Colour pipeline (Q5).** `SceneView` sets `SRGBColorSpace` output and `AgXToneMapping` for every
  scene; the wireframe's material sets `toneMapped: false`, and Spark does not tone map, so display
  colours pass unchanged and their readbacks need no change. The model readback compares against
  colours passed through sRGB encoding and three.js's AgX, ported to numpy from three's own shader
  source so the two cannot drift. Test colours are mid-tones, which a wrong curve cannot hide.
  The splats are checked by eye on the Pixel: they were drawn too dark before.
- **Serve (Q7).** `AbyssPaths.models_fol` at `~/data/models/`, a `/models/` route on the same
  `send_inside` handler as `/splats/`, `ServeConfig.models_dir`. `/models/face_landmarker.task`
  already exists and is matched first. Tests in `tests/ui/test_serve.py`
  beside the splat ones.
- **Placement.** The splat placement shape (`file`, `position`, `quaternion`, `scale`), read by the
  same loader in `config.js`, generalised rather than copied. An optional `environment` names the
  HDRI.
- **Scene (Q4).** `SceneView.addModel(placement)` beside `addSplat`, the loader imported only on
  that path, as Spark is. Light from the environment map only, through `PMREMGenerator`; no
  `DirectionalLight`, no shadow maps. A public model carries no baked light, so it will look flatter
  than ours will; that is expected here.
- **Headless test (Q6).** A Python writer for a minimal GLB: a few small unlit
  (`KHR_materials_unlit`) quads or octahedra of distinct colours at the five points the splat test
  uses. Read back in `make e2e` at Python-projected pixels, for three eyes. Break the frame on
  purpose (mirror, flip, camera at the origin) and see it fail.
- **Public model (Q1).** A CC0 model and HDRI from Poly Haven into `~/data/models/`, a placement
  by hand, a few centimetres behind the panel. Licence recorded beside it.
- **Rate.** The page's existing timing on the Pixel, with tracking running, on the GPU delegate,
  placed in a tier.

## Out of scope

- Our own assets and baking (phase 2), baked light (phase 3).
- KTX2 or meshopt compression, unless the public model forces it (Q8).

## Done when

- `make check` and `make e2e` pass with every page on the one pipeline; the synthetic GLB reads back
  within 2 px for three eyes, and the deliberate breakages fail.
- The public model draws on the Pixel and moves with the eye; its rate tier is in the log.
- The splat and wireframe pages draw as before, apart from the tone curve, checked on the Pixel.
