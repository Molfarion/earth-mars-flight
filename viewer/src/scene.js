// Sun, planets, orbits, lights. Scene units: 1 AU = UNIT; z is the ecliptic pole.

import * as THREE from "three";
import { CSS2DObject } from "three/addons/renderers/CSS2DRenderer.js";
import { positionAt } from "./data.js";
import { setMath } from "./math.js";

export const UNIT = 10; // scene units per AU
const AU_KM = 149597870.7;
const SHOWN_RADIUS = { sun: 0.35, planet: 0.09 }; // enlarged sizes, scene units
const MIN_PX = { main: 8, context: 4 }; // smallest planet radius on screen
const TEXTURES = "assets/textures/"; // <name>.jpg, Solar System Scope (CC BY 4.0)
const loader = new THREE.TextureLoader();

// Unit sphere with the poles along z (the ecliptic pole), for equirectangular maps.
function sphereGeometry(widthSegments, heightSegments) {
  return new THREE.SphereGeometry(1, widthSegments, heightSegments).rotateX(Math.PI / 2);
}

// Put the texture assets/textures/<name>.jpg on the material; keep the plain colour if
// the file is missing (the viewer still works without the textures).
function applyTexture(material, name) {
  loader.load(
    `${TEXTURES}${name}.jpg`,
    (texture) => {
      texture.colorSpace = THREE.SRGBColorSpace;
      texture.anisotropy = 4;
      material.map = texture;
      material.color.set(0xffffff);
      material.needsUpdate = true;
    },
    undefined,
    () => console.info(`текстура ${name}.jpg недоступна, використано колір`),
  );
}

export function planetMesh(name, color) {
  const material = new THREE.MeshStandardMaterial({ color, roughness: 0.9 });
  applyTexture(material, name);
  return new THREE.Mesh(sphereGeometry(64, 32), material);
}

// Random stars far away: a background only, not the real sky.
export function makeStars(radius) {
  let seed = 1;
  const random = () => (seed = (seed * 48271) % 2147483647) / 2147483647; // always the same
  const group = new THREE.Group();
  for (const [count, size, opacity] of [[1600, 1, 0.45], [350, 1.6, 0.7], [60, 2.4, 0.9]]) {
    const positions = [];
    for (let k = 0; k < count; k++) {
      const z = 2 * random() - 1;
      const angle = 2 * Math.PI * random();
      const r = Math.sqrt(1 - z * z);
      positions.push(radius * r * Math.cos(angle), radius * r * Math.sin(angle), radius * z);
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
    const options = { color: 0xdfe6ff, size, sizeAttenuation: false, transparent: true, opacity };
    group.add(new THREE.Points(geometry, new THREE.PointsMaterial({ ...options, depthWrite: false })));
  }
  return group;
}

// Remove from the scene and free the GPU memory (except the shared glow texture).
export function disposeGroup(group) {
  group.removeFromParent();
  group.traverse((object) => {
    if (object.isCSS2DObject) object.element.remove();
    if (!object.isSprite) object.geometry?.dispose();
    object.material?.dispose();
  });
}

// Scene units per screen pixel at a point; height: of the view, px.
export function worldPerPixel(camera, position, height) {
  const tan = Math.tan((camera.fov * Math.PI) / 360);
  return (2 * camera.position.distanceTo(position) * tan) / height;
}

// Soft round glow: a sprite of the given size in radii of its parent.
let glowTexture = null;
export function makeGlow(color, size) {
  if (!glowTexture) {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 128;
    const ctx = canvas.getContext("2d");
    const gradient = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
    gradient.addColorStop(0, "rgba(255,255,255,0.9)");
    gradient.addColorStop(0.4, "rgba(255,255,255,0.4)");
    gradient.addColorStop(1, "rgba(255,255,255,0)");
    ctx.fillStyle = gradient;
    ctx.fillRect(0, 0, 128, 128);
    glowTexture = new THREE.CanvasTexture(canvas);
  }
  const sprite = new THREE.Sprite(
    new THREE.SpriteMaterial({ map: glowTexture, color, transparent: true, depthWrite: false }),
  );
  sprite.scale.setScalar(size);
  return sprite;
}

// A label sits at the centre of its body; the gap (px on screen) keeps the text off it
// from any viewpoint.
export function setLabelGap(label, px) {
  label.element.style.padding = `${Math.round(px) + 3}px`;
}

export function setLabelText(label, text) {
  setMath(label.element.firstChild, text);
}

export function toScene([x, y, z]) {
  return new THREE.Vector3(x * UNIT, y * UNIT, z * UNIT);
}

export function makeLabel(text, kind = "") {
  const div = document.createElement("div");
  div.className = "label";
  const span = document.createElement("span");
  span.className = kind;
  setMath(span, text);
  div.append(span);
  const label = new CSS2DObject(div);
  label.center.set(0.5, 1);
  return label;
}

function orbitLine(points, color, opacity) {
  const geometry = new THREE.BufferGeometry().setFromPoints(points.map(toScene));
  const material = new THREE.LineBasicMaterial({ color, transparent: true, opacity });
  return new THREE.Line(geometry, material);
}

// A planet: sphere + orbit line + label, moved with update(time).
class Planet {
  constructor(body, { opacity = 0.55, minPx = MIN_PX.main } = {}) {
    this.body = body;
    this.minPx = minPx;
    this.group = new THREE.Group();
    this.mesh = planetMesh(body.name, body.color);
    this.label = makeLabel(body.label, minPx === MIN_PX.main ? "main" : "context");
    this.glow = makeGlow(body.color, 4.5);
    this.mesh.add(this.label, this.glow);
    this.orbit = orbitLine(body.orbit, body.color, opacity);
    this.group.add(this.mesh, this.orbit);
    this.setRealScale(false);
  }

  setRealScale(real) {
    const r = real ? (this.body.radius_km / AU_KM) * UNIT : SHOWN_RADIUS.planet;
    this.baseRadius = r;
    this.real = real;
  }

  // Never smaller than minPx on screen (unless the real size is asked for).
  fitToView(camera, height) {
    const unit = worldPerPixel(camera, this.mesh.position, height);
    const r = this.real ? this.baseRadius : Math.max(this.baseRadius, this.minPx * unit);
    this.mesh.scale.setScalar(r);
    this.glow.visible = !this.real && r > this.baseRadius; // a far-view aid only
    setLabelGap(this.label, r / unit);
  }

  // radius as drawn close up, scene units
  get radius() {
    return this.baseRadius;
  }

  update(time) {
    const p = positionAt(this.body, time);
    this.mesh.visible = p !== null;
    if (p) this.mesh.position.copy(toScene(p));
  }

  get position() {
    return this.mesh.position;
  }

  set visible(v) {
    this.group.visible = v;
  }
}

export function buildScene(container, data) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x05070d);

  scene.add(makeStars(4000));

  // Sun: emissive sphere + point light at the origin
  const sunMaterial = new THREE.MeshBasicMaterial({ color: 0xffc84a });
  applyTexture(sunMaterial, "sun");
  const sun = new THREE.Mesh(sphereGeometry(48, 24), sunMaterial);
  sun.scale.setScalar(SHOWN_RADIUS.sun);
  const sunLabel = makeLabel("Сонце", "context");
  sun.add(sunLabel, makeGlow(0xffb030, 5));
  scene.add(sun);
  scene.add(new THREE.PointLight(0xffffff, 3, 0, 0));
  scene.add(new THREE.AmbientLight(0xffffff, 0.8));

  // Ecliptic reference: faint polar grid up to 2 AU
  const grid = new THREE.PolarGridHelper(2 * UNIT, 12, 4, 96, 0x1d2333, 0x1d2333);
  grid.rotation.x = Math.PI / 2; // helper lies in x-z; the ecliptic here is x-y
  scene.add(grid);

  // Earth and Mars of each ephemeris (one set visible at a time), context planets
  const sets = {};
  for (const [key, eph] of Object.entries(data.ephemerides)) {
    sets[key] = {};
    for (const body of eph.bodies) {
      const planet = new Planet(body);
      sets[key][body.name] = planet;
      scene.add(planet.group);
    }
  }
  const context = data.context.map((body) => new Planet(body, { opacity: 0.25, minPx: MIN_PX.context }));
  for (const planet of context) scene.add(planet.group);

  const fitSun = (camera, height) =>
    setLabelGap(sunLabel, SHOWN_RADIUS.sun / worldPerPixel(camera, sun.position, height));

  return { scene, fitSun, sets, context };
}
