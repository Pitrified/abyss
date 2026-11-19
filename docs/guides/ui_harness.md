# The UI harness

How to serve the browser UIs, run them in Chromium with a recorded face as the camera, and watch
what they do. Everything here runs headless, so it works on g7 unattended and in a cloud session.

## Commands

```bash
make vendor   # fetch and hash-check three.js, tasks-vision and the test portrait
make clip     # write build/clips/synthetic_face.mjpeg
make serve    # serve the UIs on http://127.0.0.1:8001/
make e2e      # the browser tests; not part of `make check`
```

`make e2e` needs a Chromium. In a cloud session one is already installed under
`PLAYWRIGHT_BROWSERS_PATH` and is found automatically. On g7, once:

```bash
uv run --no-sync playwright install chromium
```

`ABYSS_CHROMIUM=/path/to/chrome` overrides both.

## What gets served

| URL | From |
| --- | --- |
| `/phone_web/` | `ui/phone_web/`, the page itself |
| `/probe/` | `ui/probe/`, what a device reports about itself, as JSON to copy |
| `/vendor/<npm name>/<path>` | `cache/vendor/`, at the version `ui/vendor.toml` pins |
| `/models/face_landmarker.task` | the model the Python pipeline loads, through pose-tools' `ModelManager` |
| `/clips/<name>` | `build/clips/` |
| `/version.js` | `export const VERSION`, a hash of every file under `ui/`, computed per request |
| `/config.json?camera=&viewer=&screen=` | device configs from `abyss_devices.py` and the constants of the maths |
| `/scene.json?screen=` | the scene for that panel, as segments from `abyss.render.scene.window_box` |
| `/splats/<name>` | `~/data/splats/`: Gaussian splats and their placement files; `make e2e` serves `build/splats/` instead |
| `/models/<path>` | `~/data/models/`: glTF models, their textures, HDRIs and placement files; `make e2e` serves `build/models/` instead. The face model's path is matched first |

`ui/vendor.toml` is the only third-party thing in git. Each npm package is pinned by version and by
the integrity hash the registry publishes; `make vendor` checks every tarball against it and records
a sha256 for every extracted file. The server checks each file against that record on every request
and answers 500 rather than serve one that changed. To bump a package, change its `version` and
`integrity` (both from `npm view <name>@<version> dist.integrity`, or from
`https://registry.npmjs.org/<name>/<version>`), then run `make vendor`.

Every response carries a Content-Security-Policy. `connect-src 'self'` is the line that matters:
`@mediapipe/tasks-vision` posts usage logs to `odml.pa.googleapis.com` every minute, and the
policy is what stops it. The page cannot load or send anything to any host but the one serving it,
and `make e2e` fails if it tries.
No inline script runs either, with one exception: the page's import map, which maps `three` to the
vendored copy for Spark, is allowed by its SHA-256. The server hashes the import maps of each HTML
page it sends, so editing one needs nothing else.

The page ports the eye position maths to JavaScript, but none of its numbers: device configs and
constants (MediaPipe's assumed field of view, the eye offset in the face model, the bootstrap
length, the filter width) come from `/config.json`, built from the Python modules that define them.

## Page parameters

| Parameter | Effect |
| --- | --- |
| `source=/clips/<name>.mjpeg` | read the clip instead of the camera, one inference per frame, in order |
| `camera=<key>` | camera registry key; default `pixel7pro_front`. Use `unknown_clip` for the synthetic clip |
| `viewer=<key>` | viewer registry key |
| `screen=<key>` | screen registry key; draws the scene for that panel through the off-axis projection |
| `eye=<x,y,z>` | no tracking: draw one frame for this camera-frame eye, in metres; needs `screen=` |
| `size=<WxH>` | output size, one drawn pixel per CSS pixel, for tests that read frames back; by default the picture is the largest with the panel's aspect that fits the window, refits when the window changes, and draws at `devicePixelRatio` |
| `scale=<float>` | freeze the head scale instead of bootstrapping it |
| `delegate=GPU` | MediaPipe delegate; CPU by default |
| `fps=<float>` | the clip's frame rate, for VIDEO-mode timestamps; default 30, which `make clip` writes |
| `splat=<name>` | also draw the Gaussian splat placed by `/splats/<name>.json`; needs `screen=` |
| `model=<name>` | also draw the glTF model placed by `/models/<name>.json`; needs `screen=` |
| `tonemap=off` | no AgX: lit colours go straight to sRGB, to compare light with a Cycles render |
| `keep=<fraction>` | thin the splat evenly to this share of its splats; thinned splats keep their base colour only |
| `sweep=<k,k,...>` | camera only: draw the splat at each share in turn, 3 s to settle and 7 s measured, logging the rate tier of each and a table at the end on `window.abyss.sweep` |

With `source=`, the page publishes one entry per frame on `window.abyss.track` and sets
`window.abyss.status` to `done` at the end. With the camera it keeps `window.abyss.latest` current.
With `screen=`, each entry also carries the view projection `matrix` it drew with, row-major.

## Splats

A splat is a file and a placement file beside it, `~/data/splats/<name>.json`:

```json
{"file": "butterfly.spz", "position": [0.0, 0.0, -0.03], "quaternion": [1, 0, 0, 0], "scale": 0.04}
```

`position` is in metres in the screen frame (the panel at `z = 0`, the viewer at positive `z`), the
`quaternion` is `x, y, z, w`, and `scale` multiplies the file's units. Every format Spark reads
works: `.spz`, `.ply`, `.splat`, `.ksplat`, `.sog`. Files from 3DGS tools are usually `y` down and
`z` forward, and `[1, 0, 0, 0]`, half a turn about `x`, stands them upright behind the panel.

**A captured room is placed at full size, with the viewer inside it.** Shrunk to fit behind the
panel, a room reads as a dollhouse seen from outside: its ceiling sits below the eye, and lowering
the face shows less of it, which looks like a vertical flip. Put the splat's capture point (one of
the cameras it was trained from) at a typical eye, `TYPICAL_EYE_M` in `abyss.ui.splat`, and the
panel behaves as a window: a lower eye sees more ceiling.

**Training on g7.** `scripts/train_splat.py <scene> <name>` trains with gsplat's
`examples/simple_trainer.py` in gsplat's own environment (`~/repos/gsplat`, its `.venv`), converts
the PLY to SPZ with Spark's `transcodeSpz` in headless Chromium (`abyss.ui.spz`), and writes the
placement with `placement_at_camera`. Up is the capture cameras' mean up (`capture_up`), not the
training frame's z: gsplat turns the world to the point cloud's axes, which rolled a corridor 27
degrees. For a capture that circles a subject the script picks the camera far out and facing the
middle; for anything else pass `--camera`, and `--scale` for metres per unit. `<scene>` is COLMAP's layout,
`images/` and `sparse/0/`; gsplat scales the intrinsics to the images it finds, so an `images`
folder of downscaled copies trains at that size. Each step is skipped when its output exists.

SwiftShader draws a real splat at about 2 s a frame, so `make e2e` uses a five-point splat that
`abyss.ui.splat` writes. On g7, Chromium uses the GPU with `--use-angle=vulkan` (seen: 2M splats at
40 fps at the Pixel's resolution, headless).

## Models

A glTF model (`.glb`, or `.gltf` with its files beside it) is placed the same way, by
`~/data/models/<name>.json`:

```json
{"file": "chair/chair_1k.gltf", "position": [0.0, -0.05, -0.2], "quaternion": [0, 0, 0, 1], "scale": 1, "environment": "studio_1k.hdr"}
```

`file` and `environment` are paths below `~/data/models/`. glTF is metric, `y` up, with an asset's
front facing `+z`, which is the screen frame's own convention, so a model needs no rotation and,
at `scale` 1, is its real size. There are no lights in the page: the light of a scene is baked into
its textures, and the environment map gives the reflections. `environment` names an equirectangular
`.hdr`; without one the model is lit by three's generated `RoomEnvironment`.
`window.abyss.model` holds `{ name, file, meshes, triangles }` once it is loaded.

A placement may also carry `"light_map": {"intensity": <float>}`. glTF has no light map slot, so a
baked light map rides in each material's occlusion slot on the second UV set; with `light_map` the
page moves it to three's `lightMap`, decodes it as sRGB and multiplies it by `intensity`. The light
map already holds the scene's indirect light, and three adds the environment's diffuse light to a
light map's, so the page removes the environment's diffuse term from those materials and keeps
its specular, which is what moves with the eye. The patch replaces one line of three's
`lights_fragment_maps` chunk, and the page throws `ShaderPatchError` if a three.js upgrade
changed that line. [`gltf_assets.md`](gltf_assets.md) says how a light map is baked.

`make e2e` checks the model path with a GLB of five unlit octahedra that `abyss.ui.model` writes,
in mid-tone colours, at the test splat's points: each is looked for at its Python-projected pixel
in the colour `abyss.ui.tonemap` predicts. One takes its colour only from an embedded PNG, and the
test fails on any console error, since a texture that fails to load says so only there. A second
GLB, a light-mapped quad with no specular, is read back at the colour the light map alone gives;
with the environment's diffuse light added as well it comes out 205 against 122.

## Colour

Every page has one colour pipeline: sRGB output and AgX tone mapping. AgX applies to what is lit,
which is scene-linear light, so a highlight rolls off rather than clipping. What is already a
display colour is not tone mapped: the wireframe's palette (`toneMapped: false`) and a splat, which
is a photograph (Spark never tone maps). So a colour the scene names is the colour on the canvas.
`abyss.ui.tonemap` is a numpy port of three's AgX and sRGB GLSL, which is how a test predicts the
pixel a lit colour becomes.

Every frame also updates `window.abyss.timing`: `last` and a rolling `median` over 60 frames of
`landmarker`, `eye`, `matrix` and `draw` in milliseconds, their `total`, the frame `interval`, and
`fps`. A stage a frame skipped is absent, not zero. `draw` is the WebGL calls only; a slow GPU shows
in `interval`. With the camera, the status line shows the fps. A tap anywhere enters fullscreen and
tries the portrait lock; `window.abyss.display` says whether it is fullscreen and what the lock did
(`"locked"` or the error name; desktop Chromium refuses it).

The top-right corner shows the served UI's version, `ui <hash>`, from `/version.js`. That route is
`no-store` and files are revalidated by `ETag` on every load, so it should always match
`curl -s <server>/version.js`; an older hash on a device
means it is running a stale copy. Next to it, the **log** button copies a header (version, URL,
user agent, camera, output, display, median timings) and `window.abyss.log` to the clipboard: the
newest 500 lines of events (config, camera, output size, scale ready, fullscreen, lock, errors) and
one summary line a second with the eye, fps and stage medians. If the clipboard is refused it shows
the text selected instead. The button does not count as the fullscreen tap.

While the page loads, the status line counts seconds and names the phase (`modules`, `config`,
`scene`, `landmarker`, `camera`); `js/boot.js` runs it, a classic script loaded before the modules,
since nothing in `app.js` runs until three.js and tasks-vision have arrived. Log times are seconds
since navigation, so the first line's stamp is how long the modules took. After `landmarker ready`
the log lists every download over 50 kB with its size, start and duration: the time between the
`.wasm` finishing and `landmarker ready` is compiling and setup, not the network.

The scene is drawn by three.js from the served segments. three.js's own cameras cannot express an
off-axis frustum, so a bare `THREE.Camera` sits at the eye, unrotated, and carries the off-axis
frustum as its projection matrix; three multiplies it by the translation to the eye, which gives
abyss's view projection. The camera has to be at the eye, not at the origin with the whole matrix
as its projection: Spark sorts splats from the camera's position. `Matrix4.set` takes row-major arguments; passing the matrix to `fromArray`
instead transposes it, and only the picture tests in `tests/e2e/test_page_scene.py` notice.

## Caching and compression

Files go out with an `ETag`, their content hash, and `Cache-Control: no-cache`: the browser keeps
them and asks on every load, and the server answers a bodyless 304 when nothing changed. Text and
WebAssembly over 1 kB are gzipped when the client accepts it. Together that takes a first load from
about 18 MB to about 7.5 MB and a reload to a few kB, which matters over a relayed tailnet link,
measured at 70 to 140 kB/s. The generated routes, `/config.json`, `/scene.json` and `/version.js`,
stay `no-store`. The server speaks HTTP/1.1 for this: on an HTTP/1.0 response Chromium does not
revalidate a `fetch()` by `ETag`, and tasks-vision fetches its `.wasm` and the model that way.

`phone_web/index.html` preloads those two files, so they download from the start alongside the
modules rather than one after the other once tasks-vision runs. The preloads must match how
tasks-vision fetches (same origin, `credentials: "same-origin"`, hence `as="fetch" crossorigin`),
or the browser downloads each file twice; `test_large_files_are_preloaded_once` checks that.

## The camera

Chromium's fake capture device plays a file as the webcam, through the same `getUserMedia` path a
real one takes. The tests and the drive script launch Chromium with it pointed at
`build/clips/synthetic_face.mjpeg`: a public-domain portrait moved along a known path (left-right,
up-down, closer), 720x1280 like a phone held upright, four seconds, looped. The path is in
`abyss.ui.clip.face_path`, so a test knows where the eyes are in every frame.

The clip is regenerated on every run (about a second), so it can never disagree with the code that
describes it.

## Watching a page

`scripts/drive_ui.py` serves, opens a UI with the clip as the camera, runs steps, and prints the
browser console, page errors, failed requests and the server log as one time-ordered stream:

```bash
uv run --no-sync python scripts/drive_ui.py \
    --do "until window.abyss.frames > 20" --do state --do "shot running"
```

Screenshots go to `build/ui/`. `--headed` opens a window, which needs a display; `--no-camera`
launches with no fake device; `--viewport` defaults to a Pixel 7 Pro held upright.

Use it when `make e2e` fails and the question is where between the camera and the canvas the thing
stopped. It is not a test: nothing it prints is compared against anything.

## Reading the page from outside

The page publishes its state on `window.abyss`, so a test reads what the page knows rather than
guessing from pixels. Wait on it with `abyss.ui.browser.wait_until`, not Playwright's
`wait_for_function`: the latter evaluates its predicate with `eval` inside the page, and the
page's policy correctly refuses that.
