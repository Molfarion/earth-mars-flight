// Close-up of an impulse: the circular orbit, the hyperbola of the patched conics and
// the velocities. A scene of its own, centred on the planet; 1 unit = the planet's radius.
//
// The model gives the vector v_inf and the radius of the orbit, but not the plane of the
// hyperbola: here it is the plane of v_inf that is the closest to the ecliptic, prograde.

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { Line2 } from "three/addons/lines/Line2.js";
import { LineGeometry } from "three/addons/lines/LineGeometry.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { CSS2DRenderer } from "three/addons/renderers/CSS2DRenderer.js";
import { Arrow } from "./arrows.js";
import { formatNumber } from "./data.js";
import { hyperbola, MU_EARTH, MU_MARS, R_PARK, R_TARGET } from "./physics.js";
import {
  disposeGroup, makeGlow, makeLabel, makeStars, planetMesh, setLabelGap, worldPerPixel,
} from "./scene.js";
import { Timeline } from "./timeline.js";

const HYPERBOLA_S = 4500; // shown part of the hyperbola, s
const RATE = { normal: 600, burn: 120 }; // simulated seconds per second; slower near the impulse
const BURN_S = 180;
const MARKER_PX = 7;

// perKms: length of the velocity arrows, planet radii per km/s
const KINDS = {
  dep: { of: "Землі", mu: MU_EARTH, radius: 6378.137, r: R_PARK, perKms: 0.15 },
  arr: { of: "Марса", mu: MU_MARS, radius: 3396.19, r: R_TARGET, perKms: 0.25 },
};

const kms = (x, digits = 2) => `${formatNumber(x, digits)} км/с`;

function clock(seconds) {
  const minutes = Math.round(Math.abs(seconds) / 60);
  const sign = seconds < 0 && minutes > 0 ? "−" : "+";
  return `T ${sign} ${Math.floor(minutes / 60)}:${String(minutes % 60).padStart(2, "0")}`;
}

function fatLine(points, color, options) {
  const geometry = new LineGeometry();
  geometry.setPositions(points.flatMap((p) => p.toArray()));
  const line = new Line2(geometry, new LineMaterial({ color, transparent: true, ...options }));
  line.computeLineDistances();
  return line;
}

export class Maneuver {
  // ui: elements {play, slider, marks, time}; onLive(entries): rows for the panel
  constructor(canvas, container, ui, onLive) {
    this.ui = ui;
    this.onLive = onLive;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x05070d);
    this.scene.add(makeStars(800));
    this.sun = new THREE.DirectionalLight(0xffffff, 2.5);
    this.scene.add(this.sun, new THREE.AmbientLight(0xffffff, 0.45));
    this.planets = { dep: planetMesh("earth", 0x3f7fd0), arr: planetMesh("mars", 0xc8602f) };
    for (const mesh of Object.values(this.planets)) this.scene.add(mesh);

    this.camera = new THREE.PerspectiveCamera(45, 1, 1e-3, 1e4);
    this.camera.up.set(0, 0, 1);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.minDistance = 1.5;
    this.controls.maxDistance = 60;
    this.controls.enabled = false;

    this.labels = new CSS2DRenderer();
    this.labels.domElement.className = "labels";
    this.labels.domElement.hidden = true;
    container.append(this.labels.domElement);

    this.rate = { value: RATE.normal }; // in place of the speed menu
    this.timeline = new Timeline(1, {
      play: ui.play,
      slider: ui.slider,
      marks: ui.marks,
      speed: this.rate,
      onChange: (t) => this.update(t),
    });
    this.timeline.enabled = false;
  }

  // kind: "dep" or "arr"; vInf: [x, y, z], km/s; sunward, motion: unit vectors (Vector3) to
  // the Sun and along the planet's motion; color: of the trajectory
  show(kind, { vInf, sunward, motion, color }) {
    if (this.group) disposeGroup(this.group);
    this.group = new THREE.Group();
    this.scene.add(this.group);
    this.kind = kind;
    const k = KINDS[kind];
    const dep = kind === "dep";

    const speed = Math.hypot(...vInf);
    const s = new THREE.Vector3(...vInf).divideScalar(speed);
    const h = new THREE.Vector3(0, 0, 1).addScaledVector(s, -s.z).normalize();
    this.curve = hyperbola(k.mu, k.r, speed);
    // p: to the periapsis, i.e. the asymptote turned back by the true anomaly of infinity;
    // q: the direction of motion there
    const nu = Math.acos(-1 / this.curve.e);
    this.p = dep ? s.clone().applyAxisAngle(h, -nu) : s.clone().negate().applyAxisAngle(h, nu);
    this.q = h.clone().cross(this.p);
    this.vCircle = Math.sqrt(k.mu / k.r);
    const vPeri = this.curve.at(0).speed;
    const dv = vPeri - this.vCircle;

    // --- lines
    const n = 160;
    const steps = Array.from({ length: n + 1 }, (_, i) => i / n);
    const ring = steps.map((w) => {
      const angle = 2 * Math.PI * w;
      return this.place(k.r * Math.cos(angle), k.r * Math.sin(angle));
    });
    const branch = steps.map((w) => {
      const { x, y } = this.curve.at((dep ? w : w - 1) * HYPERBOLA_S);
      return this.place(x, y);
    });
    const foot = s.clone().cross(h).multiplyScalar(this.curve.b / k.radius);
    const along = (d) => foot.clone().addScaledVector(s, d); // the asymptote
    const asymptote = dep ? [along(-2), along(5)] : [along(-5), along(2)];
    this.group.add(
      fatLine(ring, 0xffffff, { linewidth: 1.8, opacity: 0.8 }),
      fatLine(branch, color, { linewidth: 3.5 }),
      fatLine(asymptote, color, { linewidth: 1, opacity: 0.5, dashed: true, dashSize: 0.15, gapSize: 0.12 }),
    );

    // --- arrows: at the impulse, head to tail; far away; around the planet
    this.arrows = [];
    const add = (arrow, origin, dir, length) => {
      this.group.add(arrow.set(origin, dir, length, 0.2).group);
      this.arrows.push(arrow);
    };
    const outside = { labelDir: this.p };
    const peri = this.place(k.r, 0);
    const tip = (v) => peri.clone().addScaledVector(this.q, v * k.perKms);
    const dvText = `Δv = ${kms(dv, 3)}`;
    if (dep) {
      add(new Arrow("#ffffff", kms(this.vCircle), outside), peri, this.q, this.vCircle * k.perKms);
      add(new Arrow("#ffd54a", dvText), tip(this.vCircle), this.q, dv * k.perKms);
    } else {
      add(new Arrow("#ffffff", kms(vPeri)), peri, this.q, vPeri * k.perKms);
      const start = tip(vPeri).addScaledVector(this.p, 0.35);
      add(new Arrow("#ffd54a", dvText, outside), start, this.q.clone().negate(), dv * k.perKms);
    }
    const grey = { width: 1.5 };
    add(new Arrow(color, `v∞ = ${kms(speed)}`), along(dep ? 3.5 : -5), s, 1.5);
    add(new Arrow("#9aa3b5", `рух ${k.of}`, grey), motion.clone().multiplyScalar(1.5), motion, 1);
    add(new Arrow("#ffc84a", "до Сонця", grey), sunward.clone().multiplyScalar(1.5), sunward, 1);

    // --- spacecraft, planet, light, view
    this.marker = new THREE.Mesh(
      new THREE.OctahedronGeometry(1),
      new THREE.MeshBasicMaterial({ color: 0xffffff }),
    );
    const label = makeLabel("КА", "craft");
    label.center.set(1, 1); // up and to the left: the arrows have their labels on the right
    setLabelGap(label, MARKER_PX);
    this.marker.add(makeGlow(color, 5), label);
    this.group.add(this.marker);
    for (const [key, mesh] of Object.entries(this.planets)) mesh.visible = key === kind;
    this.sun.position.copy(sunward).multiplyScalar(100);
    this.controls.target.copy(s).multiplyScalar(dep ? 1.2 : -1.2); // the side of the hyperbola
    this.camera.position.set(0, -6, 12).add(this.controls.target);

    // --- clock: half a turn before the launch, a full one after the arrival
    const period = (2 * Math.PI * k.r) / this.vCircle;
    const [start, end] = dep ? [-period / 2, HYPERBOLA_S] : [-HYPERBOLA_S, period];
    const band = document.createElement("div");
    band.className = "band";
    band.style.left = `${(-start / (end - start)) * 100}%`;
    const tick = document.createElement("span");
    tick.className = "start";
    tick.textContent = "імпульс";
    band.append(tick);
    this.ui.marks.replaceChildren(band);
    const { timeline } = this;
    timeline.setRange(start, end, start);
    timeline.set(start);
    if (!timeline.playing) timeline.toggle();
  }

  // a point of the orbit plane (km; x towards the periapsis) in the scene
  place(x, y) {
    const { radius } = KINDS[this.kind];
    return this.p.clone().multiplyScalar(x / radius).addScaledVector(this.q, y / radius);
  }

  update(t) {
    const k = KINDS[this.kind];
    const onHyperbola = this.kind === "dep" ? t >= 0 : t < 0;
    const angle = (this.vCircle / k.r) * t;
    const state = onHyperbola
      ? this.curve.at(t)
      : { x: k.r * Math.cos(angle), y: k.r * Math.sin(angle), speed: this.vCircle };
    this.marker.position.copy(this.place(state.x, state.y));
    this.rate.value = Math.abs(t) < BURN_S ? RATE.burn : RATE.normal;
    this.ui.time.textContent = clock(t);
    const entries = [
      ["КА летить", onHyperbola ? "гіперболою" : "коловою орбітою"],
      ["Від імпульсу", clock(t)],
      ["Висота", `${formatNumber(Math.hypot(state.x, state.y) - k.radius, 0)} км`],
      [`Швидкість біля ${k.of}`, kms(state.speed)],
    ];
    if (this.kind === "arr") {
      entries.push(["Прицільна дальність", `${formatNumber(this.curve.b, 0)} км`]);
    }
    this.onLive(entries);
  }

  set active(on) {
    this.controls.enabled = this.timeline.enabled = on;
    this.labels.domElement.hidden = !on;
    if (!on && this.timeline.playing) this.timeline.toggle();
  }

  render(renderer, dt, height) {
    this.timeline.tick(dt);
    this.controls.update();
    const px = worldPerPixel(this.camera, this.marker.position, height);
    this.marker.scale.setScalar(MARKER_PX * px);
    for (const arrow of this.arrows) arrow.face(this.camera);
    renderer.render(this.scene, this.camera);
    this.labels.render(this.scene, this.camera);
  }
}
