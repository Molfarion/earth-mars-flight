// Arrows with a label at the tip, and the compass shown around the spacecraft.

import * as THREE from "three";
import { Line2 } from "three/addons/lines/Line2.js";
import { LineGeometry } from "three/addons/lines/LineGeometry.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { makeLabel, setLabelGap, worldPerPixel } from "./scene.js";

const Z = new THREE.Vector3(0, 0, 1);

export class Arrow {
  // labelDir: the side of the tip where the label is (Vector3; default: ahead)
  constructor(color, text, { width = 2.5, labelDir = null } = {}) {
    this.labelDir = labelDir;
    this.group = new THREE.Group();
    const geometry = new LineGeometry();
    geometry.setPositions([0, 0, 0, 0, 0, 1]);
    this.line = new Line2(geometry, new LineMaterial({ color, linewidth: width, depthTest: false }));
    // the tip of the cone is at the origin, so that it ends where the arrow ends
    const cone = new THREE.ConeGeometry(0.35, 1, 16).rotateX(Math.PI / 2).translate(0, 0, -0.5);
    this.head = new THREE.Mesh(cone, new THREE.MeshBasicMaterial({ color, depthTest: false }));
    this.label = makeLabel(text, "arrow");
    setLabelGap(this.label, 5);
    this.label.element.firstChild.style.color = color;
    this.group.add(this.line, this.head, this.label);
    for (const object of [this.line, this.head]) object.renderOrder = 10; // over the planets
  }

  // origin, dir: Vector3 (dir of unit length); length and head in scene units
  set(origin, dir, length, head) {
    this.group.position.copy(origin);
    this.group.quaternion.setFromUnitVectors(Z, dir);
    this.line.scale.z = Math.max(length - head, 1e-9);
    this.head.scale.setScalar(head);
    this.head.position.z = this.label.position.z = length;
    this.dir = dir.clone();
    return this;
  }

  // Keep the label off the arrow from this viewpoint.
  face(camera) {
    const dir = this.labelDir ?? this.dir;
    const x = dir.dot(new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0));
    const y = dir.dot(new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 1));
    const n = Math.max(Math.hypot(x, y), 1e-6);
    this.label.center.set(0.5 - (0.5 * x) / n, 0.5 + (0.5 * y) / n);
  }
}

// Directions from the spacecraft to the Sun, Earth and Mars, of constant size on screen.
export class Compass {
  constructor() {
    this.group = new THREE.Group();
    this.arrows = {
      sun: new Arrow("#ffc84a", "Сонце", { width: 1.5 }),
      earth: new Arrow("#6aabf1", "Земля", { width: 1.5 }),
      mars: new Arrow("#ff8a5c", "Марс", { width: 1.5 }),
    };
    for (const arrow of Object.values(this.arrows)) this.group.add(arrow.group);
  }

  // craft and targets {sun, earth, mars}: Vector3, scene units
  update(craft, targets, camera, height) {
    const px = worldPerPixel(camera, craft, height);
    for (const [name, arrow] of Object.entries(this.arrows)) {
      const dir = targets[name].clone().sub(craft);
      const distance = dir.length();
      arrow.group.visible = distance > 150 * px; // a body that is close is seen anyway
      if (!arrow.group.visible) continue;
      dir.divideScalar(distance);
      const origin = craft.clone().addScaledVector(dir, 22 * px);
      arrow.set(origin, dir, 75 * px, 12 * px).face(camera);
    }
  }

  set visible(v) {
    this.group.visible = v;
  }
}
