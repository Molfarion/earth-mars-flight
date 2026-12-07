// Sun, planets, orbits, lights. Scene units: 1 AU = UNIT; z is the ecliptic pole.

import * as THREE from "three";
import { CSS2DObject } from "three/addons/renderers/CSS2DRenderer.js";
import { positionAt } from "./data.js";

export const UNIT = 10; // scene units per AU
const AU_KM = 149597870.7;
const SHOWN_RADIUS = { sun: 0.35, planet: 0.09 }; // enlarged sizes, scene units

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
    this.mesh = new THREE.Mesh(
      new THREE.SphereGeometry(1, 32, 16),
      new THREE.MeshStandardMaterial({ color: body.color, roughness: 0.9 }),
    );
    this.label = makeLabel(body.label);
    this.mesh.add(this.label);
    this.orbit = orbitLine(body.orbit, body.color, opacity);
    this.group.add(this.mesh, this.orbit);
    this.setRealScale(false);
  }

  setRealScale(real) {
    const r = real ? (this.body.radius_km / AU_KM) * UNIT : SHOWN_RADIUS.planet;
    this.mesh.scale.setScalar(r);
    this.label.position.set(0, 0, 0);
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
  const sun = new THREE.Mesh(
    new THREE.SphereGeometry(SHOWN_RADIUS.sun, 48, 24),
    new THREE.MeshBasicMaterial({ color: 0xffc84a }),
  );
  sun.add(makeLabel("Сонце"));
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
