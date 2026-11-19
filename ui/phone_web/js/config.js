// Device configs and constants from the server: no number is retyped here.

export async function loadConfig({ camera, viewer, screen } = {}) {
  const query = new URLSearchParams();
  if (camera) query.set("camera", camera);
  if (viewer) query.set("viewer", viewer);
  if (screen) query.set("screen", screen);
  const response = await fetch(`/config.json?${query}`);
  if (!response.ok) {
    const err = new Error(`config: ${response.status} ${await response.text()}`);
    err.name = "ConfigError";
    throw err;
  }
  return response.json();
}

// Where a splat or model file is and how it sits in the screen frame: { file,
// position, quaternion as x y z w, scale }, from /<route>/<name>.json, where
// route is "splats" or "models". A model's may also name an `environment`, an
// HDRI beside it.
export async function loadPlacement(route, name) {
  const response = await fetch(`/${route}/${encodeURIComponent(name)}.json`);
  if (!response.ok) {
    const err = new Error(`${route} ${name}: ${response.status} ${await response.text()}`);
    err.name = "ConfigError";
    throw err;
  }
  return response.json();
}

export async function loadScene(screen) {
  const response = await fetch(`/scene.json?screen=${encodeURIComponent(screen)}`);
  if (!response.ok) {
    const err = new Error(`scene: ${response.status} ${await response.text()}`);
    err.name = "ConfigError";
    throw err;
  }
  return response.json();
}
