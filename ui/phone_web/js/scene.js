// Draw the served scene through a view projection matrix, with three.js.
//
// The scene arrives as segments in the screen frame (/scene.json). three.js's
// own cameras cannot express an off-axis frustum, so a bare Camera sits at the
// eye, unrotated, and carries the frustum as its projection matrix: three then
// multiplies projection x translation to the eye x identity model, which is
// exactly the matrix abyss computed.

//
// One colour pipeline for every page: sRGB output, and AgX tone mapping for
// what is lit, which is scene-linear light. What is already a display colour
// is not tone mapped: the wireframe's palette (toneMapped off) and a splat,
// which is a photograph (Spark never applies tone mapping). So a BGR colour
// the scene names comes out of the canvas as that BGR colour.

import * as THREE from "three";

// A scene colour, BGR 0 to 255, as display (sRGB) values.
const rgb = ([b, g, r]) => new THREE.Color().setRGB(r / 255, g / 255, b / 255, THREE.SRGBColorSpace);

// The environment's diffuse light, as three adds it beside a light map's.
const ENVIRONMENT_DIFFUSE = "iblIrradiance += getIBLIrradiance( geometryNormal );";

// A baked light map rides in a glTF's occlusion slot on its second UV set,
// since glTF has no light map slot: move each one to `lightMap`, where three
// adds it as irradiance. It is stored as 8-bit sRGB scaled into range, so it
// is decoded as sRGB and multiplied back by `intensity`. The map already holds
// the scene's indirect light, so the environment's diffuse light is dropped
// from these materials or it would be counted twice; its specular, which is
// what moves with the eye, stays.
function useLightMaps(model, intensity) {
  if (!THREE.ShaderChunk.lights_fragment_maps.includes(ENVIRONMENT_DIFFUSE)) {
    const err = new Error("three's lights_fragment_maps changed: the light map patch no longer applies");
    err.name = "ShaderPatchError";
    throw err;
  }
  model.traverse((node) => {
    const material = node.material;
    if (!node.isMesh || !material.aoMap) return;
    material.lightMap = material.aoMap;
    material.lightMap.colorSpace = THREE.SRGBColorSpace;
    material.lightMapIntensity = intensity;
    material.aoMap = null;
    material.onBeforeCompile = (shader) => {
      shader.fragmentShader = shader.fragmentShader.replace(
        "#include <lights_fragment_maps>",
        THREE.ShaderChunk.lights_fragment_maps.replace(ENVIRONMENT_DIFFUSE, ""),
      );
    };
    material.customProgramCacheKey = () => "light-mapped";
    material.needsUpdate = true;
  });
}

export class SceneView {
  // `toneMapping` false draws scene-linear light straight to sRGB, for
  // comparing light with a reference whose tone mapper is another
  // implementation of AgX.
  constructor(canvas, sceneDoc, { toneMapping = true } = {}) {
    // preserveDrawingBuffer so a test can read the frame back after drawing.
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = toneMapping ? THREE.AgXToneMapping : THREE.NoToneMapping;
    this.renderer.setClearColor(rgb(sceneDoc.background));
    this.scene = new THREE.Scene();
    const positions = sceneDoc.segments.flat(2);
    const colours = sceneDoc.colours.flatMap((c) => {
      const col = rgb(c);
      return [col.r, col.g, col.b, col.r, col.g, col.b];
    });
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
    geometry.setAttribute("color", new THREE.Float32BufferAttribute(colours, 3));
    const material = new THREE.LineBasicMaterial({ vertexColors: true, toneMapped: false });
    const lines = new THREE.LineSegments(geometry, material);
    lines.frustumCulled = false;
    this.scene.add(lines);
    this.camera = new THREE.Camera();
  }

  // A Gaussian splat, placed in the screen frame by its placement file
  // (/splats/<name>.json). Spark is imported only here, so a page without a
  // splat never downloads it. The file is loaded once and kept, so the rate
  // sweep can redraw it at several counts. Resolves to the number drawn.
  async addSplat(placement, keep = 1) {
    this.spark = await import("@sparkjsdev/spark");
    this.scene.add(new this.spark.SparkRenderer({ renderer: this.renderer }));
    this.splatSource = new this.spark.PackedSplats({ url: `/splats/${placement.file}` });
    await this.splatSource.initialized;
    this.placement = placement;
    return this.useKeep(keep);
  }

  // Draw the loaded splat thinned evenly to `keep` of its splats; thinned
  // splats keep their base colour only. Resolves to the number drawn.
  async useKeep(keep) {
    const { SplatMesh } = this.spark;
    const source = this.splatSource;
    const mesh =
      keep < 1
        ? new SplatMesh({
            constructSplats: (out) =>
              source.forEachSplat((i, center, scales, quaternion, opacity, color) => {
                if (Math.floor((i + 1) * keep) > Math.floor(i * keep)) {
                  out.pushSplat(center, scales, quaternion, opacity, color);
                }
              }),
          })
        : new SplatMesh({ splats: source });
    await mesh.initialized;
    mesh.position.set(...this.placement.position);
    mesh.quaternion.set(...this.placement.quaternion);
    mesh.scale.setScalar(this.placement.scale);
    // A mesh disposes the splats it draws, so the one drawing the loaded
    // file is only removed: the next share is thinned from that file.
    if (this.splatMesh) {
      this.scene.remove(this.splatMesh);
      if (this.splatMesh.splats !== source) this.splatMesh.dispose();
    }
    this.scene.add(mesh);
    this.splatMesh = mesh;
    return mesh.numSplats;
  }

  // A glTF model, placed in the screen frame by its placement file
  // (/models/<name>.json); glTF is metric and y-up with its front at +z, as
  // the screen frame is. The loaders are imported only here, as Spark is.
  // There are no lights: a scene's light is baked into its textures, and the
  // environment map gives the reflections. Resolves to what was loaded.
  async addModel(placement) {
    const { GLTFLoader } = await import("three/addons/loaders/GLTFLoader.js");
    const gltf = await new GLTFLoader().loadAsync(`/models/${encodeURI(placement.file)}`);
    const model = gltf.scene;
    model.position.set(...placement.position);
    model.quaternion.set(...placement.quaternion);
    model.scale.setScalar(placement.scale);
    this.scene.environment = await this.loadEnvironment(placement.environment);
    if (placement.light_map) useLightMaps(model, placement.light_map.intensity);
    this.scene.add(model);
    let meshes = 0;
    let triangles = 0;
    model.traverse((node) => {
      if (!node.isMesh) return;
      meshes += 1;
      const { index, attributes } = node.geometry;
      triangles += (index ? index.count : attributes.position.count) / 3;
    });
    return { meshes, triangles };
  }

  // The environment map: an HDRI beside the model, or three's generated room
  // when the placement names none. Prefiltered once for every roughness.
  async loadEnvironment(file) {
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    let target;
    if (file) {
      const { HDRLoader } = await import("three/addons/loaders/HDRLoader.js");
      const hdr = await new HDRLoader().loadAsync(`/models/${encodeURI(file)}`);
      hdr.mapping = THREE.EquirectangularReflectionMapping;
      target = pmrem.fromEquirectangular(hdr);
      hdr.dispose();
    } else {
      const { RoomEnvironment } = await import("three/addons/environments/RoomEnvironment.js");
      target = pmrem.fromScene(new RoomEnvironment(), 0.04);
    }
    pmrem.dispose();
    return target.texture;
  }

  // Width and height in CSS pixels; the canvas holds `pixelRatio` drawn pixels
  // per CSS pixel, so a test passes 1 to read back a frame of the size it asked.
  setSize(widthPx, heightPx, pixelRatio = 1) {
    this.renderer.setPixelRatio(pixelRatio);
    this.renderer.setSize(widthPx, heightPx);
  }

  // `view` is from eyeView: the eye in the screen frame, and the projection as
  // four rows, row-major; Matrix4.set takes row-major arguments.
  render(view) {
    this.camera.position.set(...view.eye);
    this.camera.updateMatrixWorld();
    this.camera.projectionMatrix.set(...view.projection.flat());
    this.camera.projectionMatrixInverse.copy(this.camera.projectionMatrix).invert();
    this.renderer.render(this.scene, this.camera);
  }
}
