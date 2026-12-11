// The phase angle phi = lambda_Mars - lambda_Earth: two rays from the Sun and an arc.

import * as THREE from "three";
import { Line2 } from "three/addons/lines/Line2.js";
import { LineGeometry } from "three/addons/lines/LineGeometry.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { formatNumber } from "./data.js";
import { makeLabel, setLabelText, toScene, UNIT } from "./scene.js";

const COLOR = 0x6ee7a8;
const RADIUS = 0.55 * UNIT; // of the arc: inside Venus' orbit
const N = 64;

// Degrees in (-180, 180]; positive = Mars ahead of Earth.
export function phaseAngle(earth, mars) {
  const diff = Math.atan2(mars[1], mars[0]) - Math.atan2(earth[1], earth[0]);
  return (Math.atan2(Math.sin(diff), Math.cos(diff)) * 180) / Math.PI;
}

export class PhaseAngle {
  constructor() {
    this.group = new THREE.Group();
    const line = (linewidth, opacity, points) => {
      const geometry = new LineGeometry();
      geometry.setPositions(new Array(points * 3).fill(0));
      const material = new LineMaterial({ color: COLOR, linewidth, transparent: true, opacity });
      const object = new Line2(geometry, material);
      object.frustumCulled = false; // the points change every frame
      this.group.add(object);
      return object;
    };
    this.rays = line(1.2, 0.6, 3);
    this.arc = line(3, 1, N + 1);
    this.sector = new THREE.Mesh(
      new THREE.BufferGeometry(),
      new THREE.MeshBasicMaterial({
        color: COLOR,
        transparent: true,
        opacity: 0.13,
        side: THREE.DoubleSide,
        depthWrite: false,
      }),
    );
    this.sector.frustumCulled = false;
    const index = [];
    for (let k = 1; k <= N; k++) index.push(0, k, k + 1);
    this.sector.geometry.setIndex(index);
    this.sector.geometry.setAttribute(
      "position",
      new THREE.BufferAttribute(new Float32Array((N + 2) * 3), 3),
    );
    this.label = makeLabel("", "phase");
    this.label.center.set(0.5, 0.5);
    this.group.add(this.sector, this.label);
  }

  // atLaunch: the angle is the phi_0 of the report
  update(earth, mars, atLaunch) {
    const phi = phaseAngle(earth, mars);
    const start = Math.atan2(earth[1], earth[0]);
    const at = (w, r) => {
      const a = start + (w * phi * Math.PI) / 180;
      return [r * Math.cos(a), r * Math.sin(a), 0];
    };
    this.rays.geometry.setPositions([...toScene(earth).toArray(), 0, 0, 0, ...toScene(mars).toArray()]);
    const points = Array.from({ length: N + 1 }, (_, k) => at(k / N, RADIUS));
    this.arc.geometry.setPositions(points.flat());
    const position = this.sector.geometry.attributes.position;
    points.forEach((p, k) => position.setXYZ(k + 1, ...p));
    position.needsUpdate = true;
    this.label.position.set(...at(0.5, RADIUS * 1.4));
    setLabelText(this.label, `${atLaunch ? "φ₀" : "φ"} = ${formatNumber(phi, 1)}°`);
    return phi;
  }
}
