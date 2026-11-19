---
status: draft
---

# Phase 3 - a scene behind the glass

## Overview

A composed scene that uses the window: objects behind the panel at a range of depths, its light
baked in Cycles, at a rate tier the Pixel holds with tracking. Detailed once phases 1 and 2 report.
Context: [`00_start.md`](00_start.md) Q4 and Q11, and [`01_page_gltf.md`](01_page_gltf.md) and
[`02_blender_export.md`](02_blender_export.md) for what it builds on.

## Goals

1. A scene with depth: near objects just behind the glass, far ones a metre or more back.
2. Its light baked in Cycles (Q4) as a light map, with physically based materials and reflections
   from an environment map rendered from inside the scene (Q11b), holding up beside the Cycles
   reference.
3. Its rate tier on the Pixel.
4. Optionally, the same scene with Q11's other two forms, for comparison: everything baked into
   one unlit colour image (a), and ambient occlusion only (c). Q11b is the choice for now, not a
   closed one.

## Plan

To be written when phases 1 and 2 are done.

## Out of scope

- Real-time or moving lights: the scenes are static (Q4).
- Mixing a splat and a model in one page, unless it turns out free.

## Done when

- The scene draws on the Pixel at a recorded tier and its depth reads when the head moves.
