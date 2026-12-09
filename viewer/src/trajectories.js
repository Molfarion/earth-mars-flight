// Spacecraft paths: the whole path faint, the flown part bright, a marker, events.

import * as THREE from "three";
import { positionAt, samplesUpTo } from "./data.js";
import { makeLabel, toScene } from "./scene.js";

export class Trajectory {
  constructor(data) {
    this.data = data;
    this.group = new THREE.Group();
    const points = data.xyz.map(toScene);
    const color = new THREE.Color(data.color);

    const geometry = new THREE.BufferGeometry().setFromPoints(points);
    this.full = new THREE.Line(
      geometry,
      new THREE.LineDashedMaterial({ color, dashSize: 0.15, gapSize: 0.1, transparent: true, opacity: 0.5 }),
    );
    this.full.computeLineDistances();
    this.flown = new THREE.Line(geometry.clone(), new THREE.LineBasicMaterial({ color }));

    this.marker = new THREE.Mesh(
      new THREE.OctahedronGeometry(0.07),
      new THREE.MeshBasicMaterial({ color }),
    );
    this.label = makeLabel("КА");
    this.label.position.set(0, 0, 0.09); // above the marker, not over it
    this.label.center.set(0.5, 1);
    this.marker.add(this.label);

    this.events = new THREE.Group();
    for (const ev of data.events) {
      const p = positionAt(data, ev.t);
      if (!p) continue;
      const dot = new THREE.Mesh(
        new THREE.SphereGeometry(0.03, 12, 8),
        new THREE.MeshBasicMaterial({ color }),
      );
      dot.position.copy(toScene(p));
      const label = makeLabel(ev.name, "label event");
      label.position.set(0, 0, 0.04);
      label.center.set(0.5, 1);
      dot.add(label);
      this.events.add(dot);
    }
    this.group.add(this.full, this.flown, this.marker, this.events);
  }

  update(time) {
    this.flown.geometry.setDrawRange(0, samplesUpTo(this.data.t, time));
    const p = positionAt(this.data, time);
    this.marker.visible = p !== null && this.group.visible;
    if (p) this.marker.position.copy(toScene(p));
    this.marker.rotation.z += 0.02;
  }

  // Markers and event dots have sizes fitted to the overview (~1 million km). Close to
  // the camera they would cover the planets: shrink them to keep their size on screen
  // (never larger than in the overview, refDistance = the overview camera distance).
  fitToView(camera, refDistance) {
    const fit = (obj) =>
      obj.scale.setScalar(Math.min(1, camera.position.distanceTo(obj.position) / refDistance));
    fit(this.marker);
    for (const dot of this.events.children) fit(dot);
  }

  setSelected(selected) {
    this.full.material.opacity = selected ? 0.7 : 0.25;
    this.flown.material.opacity = selected ? 1 : 0.4;
    this.flown.material.transparent = !selected;
    this.events.visible = selected;
    this.label.visible = selected;
  }

  get position() {
    return this.marker.position;
  }

  set visible(v) {
    this.group.visible = v;
  }
}
