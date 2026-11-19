---
status: in progress
---

# Phase 3 - a scene behind the glass

## Overview

A composed scene that uses the window: objects behind the panel at a range of depths, its light
baked in Cycles, at a rate tier the Pixel holds with tracking.
It needs phase 1's page path and phase 2's script, bake and Cycles reference.
Context: [`00_start.md`](00_start.md) Q4, Q11, Q12, and [`01_page_gltf.md`](01_page_gltf.md) and
[`02_blender_export.md`](02_blender_export.md).

## Goals

1. A small room (Q12), modelled at real size in metres: walls, floor, a window, a door and
   standard furniture (Q13).
2. Its light baked in Cycles as a light map, under physically based materials, with reflections
   from an environment map rendered from inside the scene (Q11b).
3. The page's frame checked against the Cycles reference at the same eye, by numbers as well as by eye.
4. Its rate tier on the Pixel, tracking running.
5. A scale sweep on the Pixel (Q12): the placement's `scale` from 1 (a keyhole onto a real-size
   room) down to the dollhouse, judged as the head moves.
5. Optionally, Q11's other two forms on the same scene for comparison: everything baked into one
   unlit colour image (a), and ambient occlusion only (c).

## Plan

- **Say what right looks like** for the scene before modelling it: which objects, at which depths,
  what the light is (a window, a lamp), what must read as the head moves.
- **Compose (Q12, Q13).** A small room built by the phase 2 script at real size: walls, floor, a
  window, a door, a table, a chair, a shelf with books, a lamp, and phase 2's three objects in it.
  Written fresh, with the sibling project's patterns; a generic builder of its ported, adapted and
  renamed, where it is clearly better. No branded products, no dependency on its repository.
  The light sources are Blender lamps, the window's daylight and emissive surfaces; they exist for
  the bake only and are not exported.
- **Scale sweep (Q12).** One file, several placements: `scale` 1, then smaller, each
  scaled about the panel centre (the position scaled with it), which is what keeps the picture a
  pretend bigger window rather than a room moved further away. A placement per value or a page parameter, whichever is less code.
  What to judge on the Pixel: whether the room reads as real-size or as a miniature, and how much of
  it is in view.
- **Light map bake.** A second UV map per object, unwrapped without overlaps and with a margin, at
  one texel density across the scene. Cycles bakes diffuse light only (direct and indirect, no
  colour), so the map is irradiance and the base colour stays in the material.
  Light is above 1, and an 8-bit image is not: store it scaled by one per-scene maximum, sRGB
  encoded for precision in the darks, with the maximum handed to the page as `lightMapIntensity`.
  Watch for banding; an HDR format is the step if it shows.
- **Getting the light map into the GLB.** glTF has no light map slot, and Blender's exporter has no
  option to export every UV map regardless of use (`export_texcoords` only switches UVs on or off;
  checked on bpy 5.2.1). Two routes, the first tried first:
  1. Carry it in the occlusion slot. Blender's "glTF Material Output" node takes an occlusion
     texture on its own UV map, so the exporter writes the image and `TEXCOORD_1`; three's loader
     makes it an `aoMap` on UV channel 1, and the page moves it to `lightMap`. Standard glTF all
     the way.
  2. Name the image in the object's custom properties, exported as glTF `extras`
     (`export_extras`), and load it in the page. Needs the second UV map exported some other way.
- **Light counted once.** three.js adds the light map and the environment map's diffuse light
  together (`lights_fragment_maps` in 0.186.1: `irradiance += lightMapIrradiance` and
  `iblIrradiance += getIBLIrradiance(...)` side by side). The light map already holds the scene's
  indirect light, so the environment's diffuse share would count it twice. The page drops the
  environment's diffuse term for materials with a light map, through `onBeforeCompile`, and keeps
  its specular term, which is what moves with the eye. Test first: a lit quad with a light map and
  an environment, read back, against the light map alone.
- **Environment map from inside the scene.** Cycles renders an equirectangular panorama from the
  scene's middle, written as Radiance `.hdr` and loaded with `HDRLoader` and `PMREMGenerator`.
  One map for the whole scene, so a reflection is right at the middle and approximate at the
  edges; a box-projected map is the step if a flat surface's reflection visibly slides wrong.
- **Check against Cycles.** The phase 2 reference at the same eye, with the scene's lamps on.
  The page's frame, drawn on g7's GPU through Chromium (`--use-angle=vulkan`), compared region by
  region by mean colour. That is what finds the light map's scale wrong or the light counted twice,
  which by eye only looks "a bit bright".
- **Pixel.** Rate tier with tracking on the GPU delegate, and the texture memory the scene
  takes (from `renderer.info`), against the bake's resolution.
- **Comparison forms (Q11a, Q11c).** If time allows: the same scene baked to one unlit colour
  image per object, and with ambient occlusion only. Side by side on the Pixel, as the head moves.

## Out of scope

- Real-time or moving lights: the scenes are static (Q4).
- Mixing a splat and a model in one page, unless it turns out free.
- KTX2 textures, unless the Pixel runs out of memory (Q8).

## Done when

- The scene draws on the Pixel at a recorded tier, its depth reads when the head moves, and its
  highlights move with the eye.
- The page's frame matches the Cycles reference region by region within a tolerance set in the
  phase, and the test with the light counted twice fails.
- The script regenerates the scene, its bakes and its environment map from nothing.
