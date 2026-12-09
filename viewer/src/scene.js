// Sun, planets, orbits, lights. Scene units: 1 AU = UNIT; z is the ecliptic pole.

import * as THREE from "three";
import { CSS2DObject } from "three/addons/renderers/CSS2DRenderer.js";
import { positionAt } from "./data.js";

export const UNIT = 10; // scene units per AU
const AU_KM = 149597870.7;
const SHOWN_RADIUS = { sun: 0.35, planet: 0.09 }; // enlarged sizes, scene units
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

// Label just above the top of a unit sphere (the label is a child of the mesh, so
// "top" scales with the sphere and the text never covers it).
function attachLabel(mesh, text) {
  const label = makeLabel(text);
  label.position.set(0, 0, 1.15);
  label.center.set(0.5, 1);
  mesh.add(label);
  return label;
}

export function toScene([x, y, z]) {
  return new THREE.Vector3(x * UNIT, y * UNIT, z * UNIT);
}

export function makeLabel(text, className = "label") {
  const div = document.createElement("div");
  div.className = className;
  div.textContent = text;
  return new CSS2DObject(div);
}

function orbitLine(points, color, opacity) {
  const geometry = new THREE.BufferGeometry().setFromPoints(points.map(toScene));
  const material = new THREE.LineBasicMaterial({ color, transparent: true, opacity });
  return new THREE.Line(geometry, material);
}

// A planet: sphere + orbit line + label, moved with update(time).
class Planet {
  constructor(body, { opacity = 0.45 } = {}) {
    this.body = body;
    this.group = new THREE.Group();
    const material = new THREE.MeshStandardMaterial({ color: body.color, roughness: 0.9 });
    applyTexture(material, body.name);
    this.mesh = new THREE.Mesh(sphereGeometry(48, 24), material);
    this.label = attachLabel(this.mesh, body.label);
    this.orbit = orbitLine(body.orbit, body.color, opacity);
    this.group.add(this.mesh, this.orbit);
    this.setRealScale(false);
  }

  setRealScale(real) {
    const r = real ? (this.body.radius_km / AU_KM) * UNIT : SHOWN_RADIUS.planet;
    this.mesh.scale.setScalar(r);
  }

  // drawn radius, scene units
  get radius() {
    return this.mesh.scale.x;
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

  // Sun: emissive sphere + point light at the origin
  const sunMaterial = new THREE.MeshBasicMaterial({ color: 0xffc84a });
  applyTexture(sunMaterial, "sun");
  const sun = new THREE.Mesh(sphereGeometry(48, 24), sunMaterial);
  sun.scale.setScalar(SHOWN_RADIUS.sun);
  attachLabel(sun, "Сонце");
  scene.add(sun);
  scene.add(new THREE.PointLight(0xffffff, 3, 0, 0));
  scene.add(new THREE.AmbientLight(0xffffff, 0.25));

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
  const context = data.context.map((body) => new Planet(body, { opacity: 0.25 }));
  for (const planet of context) scene.add(planet.group);

  return { scene, sun, sets, context };
}
