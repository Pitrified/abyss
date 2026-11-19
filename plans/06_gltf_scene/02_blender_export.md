---
status: in progress
---

# Phase 2 - Blender to GLB, three test objects

## Overview

Our own assets: built by a `bpy` script, baked where Cycles' procedural materials do not export,
written as GLB, and compared against a Cycles render of the same off-axis view.
The three objects are chosen for the three ways a material can fail to cross over.
Independent of phase 1 until the comparison, which needs the page.
Context: [`00_start.md`](00_start.md) Q2, Q3, Q9, Q10, and its section on what carries over.

## Goals

1. A script that runs Blender headless in its own environment (Q2) and writes a GLB and its
   placement file into `~/data/models/`.
2. Three objects, each a different material case:
   - **wood with a procedural grain**, which has to be baked (Q3);
   - **brushed metal**, a constant Principled material with real bevels, which exports as is;
   - **glass**, transmission or an opaque gloss, whichever the Pixel affords.
3. A Cycles render at the page's own frustum for one eye, beside the page's frame.
4. `docs/guides/gltf_assets.md` (Q10).

## Plan

- **Environment (Q2).** `scripts/` holds the Blender script with uv inline metadata pinning
  Python 3.13 and `bpy==5.2.1`, run through `uv run --script`. It cannot import abyss (3.14), so
  anything it needs from abyss arrives as a JSON file abyss writes. Check first that the bpy wheel
  bakes with Cycles on the CPU headless, and whether it sees the Quadro.
- **Say what right looks like** for each object before the first render: the checklist that ends
  the passes.
- **Build.** The objects drafted whole, then shape at draft settings, then material. Bevel
  modifiers applied on export; colours entered through the sRGB-to-linear conversion; roughness
  in the matte range unless the material is a mirror.
- **Bake (Q3).** UV-unwrap at one texel density, bake base colour, roughness and normal with the
  view transform at `Standard`, wire the images into the Principled inputs, export. Check the GLB in
  a second Blender import that nothing procedural was left behind.
- **Cycles reference (Q9).** A Cycles camera with lens shift built from abyss's frustum for one
  eye: abyss computes the camera and writes it as JSON, the Blender script reads it, so both renders
  share one source. Draft settings, side by side with the page frame from the harness. The objects
  here carry baked materials but no baked light, so the reference is lit by the same environment
  map the page uses.
- **Guide (Q10).** The patterns from `00_start.md` that held, plus what this phase finds, written as
  the as-is. Plans are not cited from it.

## Out of scope

- A scene and its baked light (phase 3).
- three.js shader ports of procedural figures: everything is baked (Q3).

## Done when

- The three GLBs load in the page through phase 1's path, and the side-by-side shows each one
  reading as its material.
- The script regenerates all three from nothing.
- `make check` passes; the guide exists.
