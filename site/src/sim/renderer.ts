import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { HDRLoader } from "three/examples/jsm/loaders/HDRLoader.js";
import type { MjData, MjModel } from "@mujoco/mujoco";
import type { CameraView } from "./types";

// MuJoCo geom types (mjtGeom).
const PLANE = 0, SPHERE = 2, CAPSULE = 3, ELLIPSOID = 4, CYLINDER = 5, BOX = 6, MESH = 7;
const TEX_ROLE_RGB = 1;
const N_TEX_ROLE = 10;
const VISIBLE_GROUPS = 3; // groups 0-2, like MuJoCo's viewer; group 3 holds collision geoms
const BACKGROUND = 0x1b333c; // site --bg, until the sky has loaded
// Sunny sky: Poly Haven "Kloofendal 48d Partly Cloudy (Pure Sky)", CC0.
const SKY_URL = `${import.meta.env.BASE_URL}sim/env/kloofendal_48d_partly_cloudy_puresky_1k.hdr`;
// three.js environments are Y-up; MuJoCo is Z-up. Turning the sky +90 degrees
// about X puts its zenith on +Z.
const SKY_ROTATION = new THREE.Euler(Math.PI / 2, 0, 0);
const SUN_DISTANCE = 3;
const SHADOW_CENTER = new THREE.Vector3(0.4, 0, 0.6); // the table

/** Draws a MuJoCo model with three.js, following data.geom_xpos / geom_xmat. */
export class SceneRenderer {
  readonly renderer: THREE.WebGLRenderer;
  readonly camera: THREE.PerspectiveCamera;
  readonly controls: OrbitControls;
  private scene = new THREE.Scene();
  private geoms: { id: number; object: THREE.Object3D }[] = [];
  private textures = new Map<number, THREE.Texture>();
  private resizeObserver: ResizeObserver;
  private hemisphere: THREE.HemisphereLight;
  private sun: THREE.DirectionalLight;
  private sky: THREE.Texture | null = null;
  private disposed = false;
  private skyEnvironment: THREE.Texture | null = null;

  constructor(private canvas: HTMLCanvasElement) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.scene.background = new THREE.Color(BACKGROUND);
    this.camera = new THREE.PerspectiveCamera(45, 1, 0.01, 50);
    this.camera.up.set(0, 0, 1);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;

    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 0.9;
    // Until the sky loads (or if it fails), a plain hemisphere light.
    this.hemisphere = new THREE.HemisphereLight(0xffffff, 0x334455, 1.4);
    this.scene.add(this.hemisphere);
    const sun = (this.sun = new THREE.DirectionalLight(0xfff4e0, 2.2));
    sun.position.set(0.8, -0.6, 2.4);
    sun.target.position.copy(SHADOW_CENTER);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    Object.assign(sun.shadow.camera, { left: -1.2, right: 1.2, top: 1.2, bottom: -1.2, near: 0.5, far: 6 });
    sun.shadow.bias = -0.0005;
    sun.shadow.normalBias = 0.002;
    this.scene.add(sun, sun.target);
    this.loadSky();

    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(canvas);
    this.resize();
  }

  /** Sunny HDRI: blurred backdrop, image-based light, and the shadow light placed at its sun. */
  private async loadSky() {
    try {
      const sky = await new HDRLoader().setDataType(THREE.FloatType).loadAsync(SKY_URL);
      if (this.disposed) {
        sky.dispose();
        return;
      }
      sky.mapping = THREE.EquirectangularReflectionMapping;
      const pmrem = new THREE.PMREMGenerator(this.renderer);
      this.skyEnvironment = pmrem.fromEquirectangular(sky).texture;
      pmrem.dispose();
      this.sky = sky;
      this.scene.background = sky;
      this.scene.backgroundBlurriness = 0.35;
      this.scene.backgroundIntensity = 0.8;
      this.scene.backgroundRotation.copy(SKY_ROTATION);
      this.scene.environment = this.skyEnvironment;
      this.scene.environmentIntensity = 0.7;
      this.scene.environmentRotation.copy(SKY_ROTATION);
      this.scene.remove(this.hemisphere);
      this.sun.intensity = 2.6;
      this.sun.position.copy(SHADOW_CENTER).addScaledVector(sunDirection(sky), SUN_DISTANCE);
    } catch {
      // Keep the plain lights and background.
    }
  }

  private resize() {
    const { clientWidth: w, clientHeight: h } = this.canvas;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  /** MuJoCo free-camera convention: azimuth/elevation in degrees about a look-at point. */
  setView(view: CameraView) {
    const az = THREE.MathUtils.degToRad(view.azimuth);
    const el = THREE.MathUtils.degToRad(view.elevation);
    const forward = new THREE.Vector3(Math.cos(el) * Math.cos(az), Math.cos(el) * Math.sin(az), Math.sin(el));
    const target = new THREE.Vector3(...view.lookat);
    this.camera.position.copy(target).addScaledVector(forward, -view.distance);
    this.controls.target.copy(target);
    this.controls.update();
  }

  /** Replace the drawn scene with this model's visible geoms. */
  build(model: MjModel) {
    this.clear();
    for (let i = 0; i < model.ngeom; i++) {
      if (model.geom_group[i] >= VISIBLE_GROUPS) continue;
      if (model.geom_rgba[i * 4 + 3] === 0 && model.geom_matid[i] < 0) continue;
      const object = this.geomObject(model, i);
      if (!object) continue;
      object.matrixAutoUpdate = false;
      this.scene.add(object);
      this.geoms.push({ id: i, object });
    }
  }

  private clear() {
    for (const { object } of this.geoms) {
      this.scene.remove(object);
      object.traverse((child) => {
        if (child instanceof THREE.Mesh) {
          child.geometry.dispose();
          (child.material as THREE.Material).dispose();
        }
      });
    }
    this.geoms = [];
    for (const texture of this.textures.values()) texture.dispose();
    this.textures.clear();
  }

  private material(model: MjModel, geom: number): THREE.MeshStandardMaterial {
    const mat = model.geom_matid[geom];
    const rgba = mat >= 0 ? model.mat_rgba.subarray(mat * 4, mat * 4 + 4) : model.geom_rgba.subarray(geom * 4, geom * 4 + 4);
    const material = new THREE.MeshStandardMaterial({
      // MuJoCo colors are display (sRGB) values, as its own renderer shows them.
      color: new THREE.Color().setRGB(rgba[0], rgba[1], rgba[2], THREE.SRGBColorSpace),
      transparent: rgba[3] < 1,
      opacity: rgba[3],
      roughness: 0.75,
      metalness: 0.05,
    });
    if (mat >= 0) {
      const tex = model.mat_texid[mat * N_TEX_ROLE + TEX_ROLE_RGB];
      if (tex >= 0) {
        const texture = this.texture(model, tex);
        if (texture) {
          material.map = texture;
          if (model.geom_type[geom] === PLANE) {
            const repeat = model.mat_texrepeat.subarray(mat * 2, mat * 2 + 2);
            material.map = texture.clone();
            material.map.wrapS = material.map.wrapT = THREE.RepeatWrapping;
            // The drawn floor is 10 m wide; texuniform repeats per metre.
            material.map.repeat.set(repeat[0] * 10, repeat[1] * 10);
            material.map.needsUpdate = true;
          }
        }
      }
    }
    return material;
  }

  private texture(model: MjModel, tex: number): THREE.Texture | null {
    if (this.textures.has(tex)) return this.textures.get(tex)!;
    if (model.tex_type[tex] !== 0) return null; // 2D only; cube and skybox are not drawn
    const width = model.tex_width[tex], height = model.tex_height[tex], channels = model.tex_nchannel[tex];
    const source = model.tex_data.subarray(model.tex_adr[tex], model.tex_adr[tex] + width * height * channels);
    const rgba = new Uint8Array(width * height * 4);
    for (let p = 0; p < width * height; p++) {
      rgba[p * 4] = source[p * channels];
      rgba[p * 4 + 1] = source[p * channels + (channels > 1 ? 1 : 0)];
      rgba[p * 4 + 2] = source[p * channels + (channels > 2 ? 2 : 0)];
      rgba[p * 4 + 3] = channels === 4 ? source[p * 4 + 3] : 255;
    }
    const texture = new THREE.DataTexture(rgba, width, height, THREE.RGBAFormat);
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.magFilter = THREE.LinearFilter;
    texture.minFilter = THREE.LinearMipmapLinearFilter;
    texture.generateMipmaps = true;
    texture.needsUpdate = true;
    this.textures.set(tex, texture);
    return texture;
  }

  private geomObject(model: MjModel, i: number): THREE.Object3D | null {
    const s = model.geom_size.subarray(i * 3, i * 3 + 3);
    let geometry: THREE.BufferGeometry;
    switch (model.geom_type[i]) {
      case PLANE:
        geometry = new THREE.PlaneGeometry(s[0] > 0 ? s[0] * 2 : 10, s[1] > 0 ? s[1] * 2 : 10);
        break;
      case SPHERE:
        geometry = new THREE.SphereGeometry(s[0], 24, 16);
        break;
      case ELLIPSOID:
        geometry = new THREE.SphereGeometry(1, 24, 16).scale(s[0], s[1], s[2]);
        break;
      case CAPSULE:
        geometry = new THREE.CapsuleGeometry(s[0], s[1] * 2, 8, 20).rotateX(Math.PI / 2);
        break;
      case CYLINDER:
        geometry = new THREE.CylinderGeometry(s[0], s[0], s[1] * 2, 28).rotateX(Math.PI / 2);
        break;
      case BOX:
        geometry = new THREE.BoxGeometry(s[0] * 2, s[1] * 2, s[2] * 2);
        break;
      case MESH:
        geometry = meshGeometry(model, model.geom_dataid[i]);
        break;
      default:
        return null;
    }
    const material = this.material(model, i);
    if (material.map && !geometry.getAttribute("uv")) material.map = null;
    const mesh = new THREE.Mesh(geometry, material);
    mesh.castShadow = model.geom_type[i] !== PLANE;
    mesh.receiveShadow = true;
    return mesh;
  }

  /** Move every drawn geom to its pose in data, then draw a frame. */
  render(data: MjData) {
    const pos = data.geom_xpos, mat = data.geom_xmat;
    for (const { id, object } of this.geoms) {
      const p = id * 3, r = id * 9;
      object.matrix.set(
        mat[r], mat[r + 1], mat[r + 2], pos[p],
        mat[r + 3], mat[r + 4], mat[r + 5], pos[p + 1],
        mat[r + 6], mat[r + 7], mat[r + 8], pos[p + 2],
        0, 0, 0, 1,
      );
      object.matrixWorldNeedsUpdate = true;
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  dispose() {
    this.disposed = true;
    this.sky?.dispose();
    this.skyEnvironment?.dispose();
    this.resizeObserver.disconnect();
    this.clear();
    this.controls.dispose();
    this.renderer.dispose();
  }
}

/**
 * World direction toward the sky's brightest pixel (the sun), using three.js's
 * equirectangular convention and SKY_ROTATION, so the shadows fall the same way
 * as the sky's own light.
 */
function sunDirection(sky: THREE.DataTexture | THREE.Texture): THREE.Vector3 {
  const { data, width, height } = sky.image as { data: Float32Array; width: number; height: number };
  let best = 0, bestLuminance = -1;
  for (let p = 0; p < width * height; p++) {
    const l = 0.2126 * data[p * 4] + 0.7152 * data[p * 4 + 1] + 0.0722 * data[p * 4 + 2];
    if (l > bestLuminance) {
      bestLuminance = l;
      best = p;
    }
  }
  // Row 0 is the top of the image (flipY puts it at v = 1).
  const u = ((best % width) + 0.5) / width;
  const v = 1 - (Math.floor(best / width) + 0.5) / height;
  const longitude = (u - 0.5) * 2 * Math.PI, latitude = (v - 0.5) * Math.PI;
  const direction = new THREE.Vector3(
    Math.cos(latitude) * Math.cos(longitude), Math.sin(latitude), Math.cos(latitude) * Math.sin(longitude),
  );
  return direction.applyEuler(SKY_ROTATION).normalize();
}

/** A MuJoCo mesh as non-indexed triangles with its per-corner normals and UVs. */
function meshGeometry(model: MjModel, mesh: number): THREE.BufferGeometry {
  const vertAdr = model.mesh_vertadr[mesh], faceAdr = model.mesh_faceadr[mesh], faceNum = model.mesh_facenum[mesh];
  const normalAdr = model.mesh_normaladr[mesh], uvAdr = model.mesh_texcoordadr[mesh];
  const vert = model.mesh_vert, face = model.mesh_face, normal = model.mesh_normal;
  const faceNormal = model.mesh_facenormal, faceUv = model.mesh_facetexcoord, uv = model.mesh_texcoord;
  const positions = new Float32Array(faceNum * 9);
  const normals = new Float32Array(faceNum * 9);
  const uvs = uvAdr >= 0 ? new Float32Array(faceNum * 6) : null;
  for (let f = 0; f < faceNum; f++) {
    for (let c = 0; c < 3; c++) {
      const corner = (faceAdr + f) * 3 + c;
      const v = (vertAdr + face[corner]) * 3;
      const n = (normalAdr + faceNormal[corner]) * 3;
      const o = (f * 3 + c) * 3;
      positions[o] = vert[v]; positions[o + 1] = vert[v + 1]; positions[o + 2] = vert[v + 2];
      normals[o] = normal[n]; normals[o + 1] = normal[n + 1]; normals[o + 2] = normal[n + 2];
      if (uvs) {
        const t = (uvAdr + faceUv[corner]) * 2;
        uvs[(f * 3 + c) * 2] = uv[t];
        uvs[(f * 3 + c) * 2 + 1] = uv[t + 1];
      }
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute("normal", new THREE.BufferAttribute(normals, 3));
  if (uvs) geometry.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
  return geometry;
}
