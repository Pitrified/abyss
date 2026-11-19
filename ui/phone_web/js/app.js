// Wiring: a source of frames, the landmarker, the eye position port, and,
// when a screen is named, the off-axis projection and the scene.
//
// Query parameters:
//   source=<url>     a clip instead of the camera, stepped frame by frame
//   camera=<key>     camera registry key (default: the server's, the Pixel)
//   viewer=<key>     viewer registry key
//   screen=<key>     screen registry key; draws the scene for that panel
//   splat=<name>     a Gaussian splat in the scene too, from /splats/; needs screen=
//   model=<name>     a glTF model in the scene too, from /models/; needs screen=
//   tonemap=off      no AgX: lit colours straight to sRGB, to compare light
//   keep=<fraction>  thin the splat to this share of its splats, for rate tests
//   sweep=<k,k,...>  camera only: draw the splat at each share in turn and log
//                    the rate of each; see sweep.js
//   eye=<x,y,z>      no tracking: draw one frame for this camera-frame eye
//   size=<WxH>       output size in pixels, one per CSS pixel, for tests;
//                    by default the picture fits the window, refits when it
//                    changes, and draws at the device pixel ratio
//   scale=<float>    freeze the head scale instead of bootstrapping it
//   delegate=GPU     MediaPipe delegate, CPU by default
//   fps=<float>      the clip's frame rate, for timestamps; 30 by default

import { eachFrame, openCamera } from "./camera.js";
import { decodeFrame, loadClip } from "./clip_source.js";
import { loadConfig, loadPlacement, loadScene } from "./config.js";
import { VERSION } from "/version.js";
import { fullscreenOnTap } from "./display.js";
import { drawEye, drawFrame } from "./draw.js";
import { extractEyeSample, eyePositionM, LiveScale } from "./eye_position.js";
import { checkAspect, eyeView } from "./frustum.js";
import { focalFitsFrame, frameGeometry } from "./geometry.js";
import { logButton } from "./log_button.js";
import { SceneView } from "./scene.js";
import { PositionSmoother } from "./smoothing.js";
import { fail, loading, log, logDownloads, setStatus, state } from "./state.js";
import { runSweep } from "./sweep.js";
import { StageTimer } from "./timing.js";
import { createLandmarker, monotonicClock } from "./tracker.js";

const params = new URLSearchParams(location.search);

// The largest size with the panel's aspect that fits the window. The frustum
// is built for the physical panel, so the picture must keep its shape: a
// stretched picture is wrong everywhere, a letterboxed one only at the edges.
function fitToWindow(screen) {
  const aspect = screen.width_m / screen.height_m;
  const width = Math.min(window.innerWidth, Math.round(window.innerHeight * aspect));
  return [width, Math.round(width / aspect)];
}

// The view for an eye, and drawing the scene through one. The picture refits
// to the window unless size= pins it, and redraws the last view, since
// resizing a canvas clears it.
function makeDrawer(config, sceneDoc) {
  if (!config.screen) return null;
  const canvas = document.getElementById("scene");
  canvas.hidden = false;
  const sceneView = new SceneView(canvas, sceneDoc, { toneMapping: params.get("tonemap") !== "off" });
  const size = params.get("size");
  let last = null;
  const resize = () => {
    const [width, height] = size ? size.split("x").map(Number) : fitToWindow(config.screen);
    const pixelRatio = size ? 1 : window.devicePixelRatio;
    checkAspect(config.screen, width, height, config.constants);
    sceneView.setSize(width, height, pixelRatio);
    state.output = { width, height, pixelRatio };
    log(`output ${width}x${height} css at ${pixelRatio}`);
    if (last) sceneView.render(last);
  };
  resize();
  if (!size) window.addEventListener("resize", resize);
  return {
    view: (eye) => eyeView(config.screen, eye, config.constants),
    render: (view) => {
      sceneView.render(view);
      last = view;
    },
    addSplat: (placement, keep) => sceneView.addSplat(placement, keep),
    addModel: (placement) => sceneView.addModel(placement),
    useKeep: (keep) => sceneView.useKeep(keep),
    // Spark sorts in a worker and shows the result on a later frame, so a
    // view that never changes is redrawn every frame rather than once.
    redrawEveryFrame: (view, onFrame) =>
      sceneView.renderer.setAnimationLoop(() => {
        sceneView.render(view);
        onFrame();
      }),
  };
}

// One frame through the pipeline, each stage timed. Returns what was learnt,
// for the track.
function process(ctx, detect, idx, msec, now) {
  const timer = ctx.timer;
  timer.begin(now);
  const result = timer.time("landmarker", detect);
  const { sample, position, smoothed } = timer.time("eye", () => locateEye(ctx, result, idx, msec));
  let matrix = null;
  if (smoothed && ctx.draw) {
    const view = timer.time("matrix", () => ctx.draw.view(smoothed));
    matrix = view.matrix;
    timer.time("draw", () => ctx.draw.render(view));
  }
  timer.end();
  state.timing = timer.summary();
  const [collected, needed] = ctx.scale.progress;
  state.scale = {
    ready: ctx.scale.isReady,
    collected,
    needed,
    value: ctx.scale.isReady ? ctx.scale.scale : null,
  };
  if (state.scale.ready && !ctx.scaleLogged) {
    log(`scale ready ${state.scale.value.toFixed(4)}`);
    ctx.scaleLogged = true;
  }
  state.frames += 1;
  return { idx, msec, sample, position, smoothed, matrix };
}

function locateEye(ctx, result, idx, msec) {
  const sample = extractEyeSample(result, ctx.geometry, idx, msec, ctx.config.constants);
  if (!sample) return { sample, position: null, smoothed: ctx.smoother.hold() };
  let position = null;
  let smoothed = null;
  ctx.scale.update(sample);
  if (ctx.scale.isReady) {
    position = eyePositionM(sample, ctx.geometry, ctx.scale.scale);
    smoothed = ctx.smoother.update(position);
  }
  state.latest = { sample, position, smoothed };
  return { sample, position, smoothed };
}

function context(config, draw, width, height) {
  const { camera } = config;
  if (!focalFitsFrame(camera, width, height)) {
    log(
      `warning: ${camera.name}'s focal is for ${camera.focal_measured_at_width}x${camera.focal_measured_at_height} ` +
        `frames and this one is ${width}x${height}, another crop: depth will be off`,
    );
  }
  const geometry = frameGeometry(camera, width, height, config.constants);
  const fixed = params.has("scale") ? Number(params.get("scale")) : undefined;
  return {
    config,
    draw,
    geometry,
    scale: new LiveScale(geometry, config.viewer, config.constants, { scale: fixed }),
    smoother: new PositionSmoother(config.constants.filter_size),
    timer: new StageTimer(),
  };
}

// One line a second for the log: where the eye is and where the time goes.
function summarize(entry) {
  const { fps, median } = state.timing;
  const ms = ["landmarker", "eye", "matrix", "draw"]
    .filter((stage) => stage in median)
    .map((stage) => `${stage} ${median[stage].toFixed(1)}`)
    .join(" ");
  return `${describe(entry)} | ${fps ? fps.toFixed(1) : "-"} fps | ms ${ms}`;
}

function describe(entry) {
  if (!entry.sample) return `frame ${entry.idx}: no face`;
  if (!entry.position) return `frame ${entry.idx}: calibrating ${state.scale.collected}/${state.scale.needed}`;
  const cm = entry.smoothed.map((v) => (v * 100).toFixed(1)).join(", ");
  return `frame ${entry.idx}: eye ${cm} cm`;
}

async function runClip(url, config, draw, landmarker) {
  state.source = url;
  const frames = await loadClip(url);
  const canvas = document.getElementById("view");
  const fps = Number(params.get("fps") ?? 30);
  let ctx = null;
  loading(null);
  state.status = "running";
  for (let idx = 0; idx < frames.length; idx++) {
    const bitmap = await decodeFrame(frames[idx]);
    if (ctx === null) {
      ctx = context(config, draw, bitmap.width, bitmap.height);
      state.camera = { label: url, width: bitmap.width, height: bitmap.height };
    }
    const msec = (idx * 1000) / fps;
    const detect = () => landmarker.detectForVideo(bitmap, msec);
    const entry = process(ctx, detect, idx, msec, performance.now());
    state.track.push(entry);
    drawFrame(canvas, bitmap);
    drawEye(canvas, entry.sample);
    bitmap.close();
    setStatus(describe(entry));
  }
  // Release the WASM graph. This also flushes tasks-vision's usage log, which
  // the server's CSP then refuses to let leave; make e2e checks both halves.
  landmarker.close();
  state.status = "done";
}

async function runCamera(config, draw, landmarker) {
  state.source = "camera";
  const video = document.getElementById("camera");
  loading("camera");
  state.camera = await openCamera(video);
  log(`camera ${state.camera.label} ${state.camera.width}x${state.camera.height}`);
  const ctx = context(config, draw, state.camera.width, state.camera.height);
  const canvas = document.getElementById("view");
  const clock = monotonicClock();
  let summarized = -Infinity;
  loading(null);
  state.status = "running";
  if (params.has("sweep")) sweep(ctx, draw).catch(fail);
  eachFrame(video, (now) => {
    const msec = clock(now);
    const entry = process(ctx, () => landmarker.detectForVideo(video, msec), state.frames, msec, now);
    drawEye(canvas, entry.sample, state.camera);
    const fps = state.timing.fps ? ` | ${state.timing.fps.toFixed(1)} fps` : "";
    setStatus(describe(entry) + fps);
    if (now - summarized >= 1000) {
      log(summarize(entry));
      summarized = now;
    }
  });
}

// The splat at each share in turn while tracking runs: state.sweep is the table.
async function sweep(ctx, draw) {
  if (!state.splat) {
    const err = new Error("sweep= needs splat=");
    err.name = "ParameterError";
    throw err;
  }
  const keeps = params.get("sweep").split(",").map(Number);
  state.sweep = await runSweep(keeps, {
    useKeep: async (keep) => {
      const count = await draw.useKeep(keep);
      Object.assign(state.splat, { keep, count });
      return count;
    },
    restartTiming: () => (ctx.timer = new StageTimer()),
    timing: () => ctx.timer.summary(),
  });
}

// No tracking at all: one frame for a given eye, for tests and for looking.
function runFixedEye(config, draw) {
  if (!draw) {
    const err = new Error("eye= needs screen= to draw anything");
    err.name = "ParameterError";
    throw err;
  }
  const eye = params.get("eye").split(",").map(Number);
  state.source = "fixed";
  state.latest = { sample: null, position: eye, smoothed: eye };
  const view = draw.view(eye);
  state.matrix = view.matrix;
  draw.render(view);
  if (state.splat) draw.redrawEveryFrame(view, () => (state.splat.drawn += 1));
  state.frames = 1;
  setStatus(`fixed eye ${eye.map((v) => (v * 100).toFixed(1)).join(", ")} cm`);
  state.status = "done";
}

async function addSplat(draw) {
  const name = params.get("splat");
  if (!draw) {
    const err = new Error("splat= needs screen= to draw anything");
    err.name = "ParameterError";
    throw err;
  }
  const keep = Number(params.get("keep") ?? 1);
  loading("splat");
  const placement = await loadPlacement("splats", name);
  const count = await draw.addSplat(placement, keep);
  state.splat = { name, keep, count, drawn: 0 };
  log(`splat ${name} ${placement.file}: ${count} splats, keep ${keep}`);
}

async function addModel(draw) {
  const name = params.get("model");
  if (!draw) {
    const err = new Error("model= needs screen= to draw anything");
    err.name = "ParameterError";
    throw err;
  }
  loading("model");
  const placement = await loadPlacement("models", name);
  const { meshes, triangles } = await draw.addModel(placement);
  state.model = { name, file: placement.file, meshes, triangles };
  log(`model ${name} ${placement.file}: ${meshes} meshes, ${triangles} triangles`);
}

async function main() {
  state.version = VERSION;
  document.getElementById("version").textContent = VERSION;
  logButton();
  log(`version ${VERSION}`);
  log(`page ${location.href}`);
  const screen = params.get("screen");
  loading("config");
  const config = await loadConfig({ camera: params.get("camera"), viewer: params.get("viewer"), screen });
  state.config = config;
  const { camera } = config;
  log(`config camera ${camera.name} mirrored ${camera.mirrored} screen ${config.screen?.name ?? "none"}`);
  if (screen) loading("scene");
  const draw = makeDrawer(config, screen ? await loadScene(screen) : null);
  if (draw) document.body.classList.add("with-scene");
  if (params.has("splat")) await addSplat(draw);
  if (params.has("model")) await addModel(draw);
  fullscreenOnTap();
  if (params.has("eye")) {
    loading(null);
    return runFixedEye(config, draw);
  }
  loading("landmarker");
  const landmarker = await createLandmarker({ delegate: params.get("delegate") ?? "CPU" });
  log("landmarker ready");
  logDownloads();
  const source = params.get("source");
  if (source) await runClip(source, config, draw, landmarker);
  else await runCamera(config, draw, landmarker);
}

main().catch(fail);
