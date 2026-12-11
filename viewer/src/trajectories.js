// Spacecraft paths: the whole path dashed, the flown part solid, a marker, events.
// Fat lines (Line2): plain WebGL lines are always 1 px wide.

import * as THREE from "three";
import { Line2 } from "three/addons/lines/Line2.js";
import { LineGeometry } from "three/addons/lines/LineGeometry.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { formatNumber, positionAt, samplesUpTo } from "./data.js";
import { disposeGroup, makeGlow, makeLabel, setLabelGap, setLabelText, toScene, UNIT, worldPerPixel } from "./scene.js";

const MARKER_PX = 7; // radius on screen
const EVENT_PX = 4;
const MISS_COLOR = "#ff6b6b";
const AU_MKM = 149.5978707; // million km per AU
const DASH_UNIT = 0.05; // scene units per pixel at which the dashes have their nominal size
const WIDTH_PX = { selected: 3.5, other: 1.5 };

export class Trajectory {
  constructor(data) {
    this.data = data;
    this.launch = data.launch ?? data.t[0]; // a path may start after the launch
    this.missed = data.planned_arrival !== undefined; // flies past Mars
    this.arrival = data.planned_arrival ?? data.t[data.t.length - 1];
    this.group = new THREE.Group();
    const color = new THREE.Color(data.color);
    const flat = data.xyz.flatMap((p) => toScene(p).toArray());
    const line = (options) => {
      const geometry = new LineGeometry();
      geometry.setPositions(flat);
      const object = new Line2(geometry, new LineMaterial({ color, transparent: true, ...options }));
      object.computeLineDistances();
      return object;
    };
    this.full = line({ dashed: true, dashSize: 0.22, gapSize: 0.16 });
    this.flown = line({});
    // from the last sample to the spacecraft
    const tip = new LineGeometry();
    tip.setPositions([0, 0, 0, 0, 0, 0]);
    this.tip = new Line2(tip, this.flown.material);
    this.tip.frustumCulled = false; // the points change every frame

    this.marker = new THREE.Mesh(
      new THREE.OctahedronGeometry(1),
      new THREE.MeshBasicMaterial({ color: 0xffffff }),
    );
    this.marker.add(makeGlow(data.color, 5));
    this.label = makeLabel("КА", "craft");
    this.label.center.set(0, 0.5); // to the right: planet labels are above, events below
    this.marker.add(this.label);

    this.events = new THREE.Group();
    for (const ev of data.events) {
      const p = positionAt(data, ev.t);
      if (!p) continue;
      const dot = new THREE.Mesh(
        new THREE.SphereGeometry(1, 16, 12),
        new THREE.MeshBasicMaterial({ color }),
      );
      dot.position.copy(toScene(p));
      const label = makeLabel(ev.name, "event");
      label.center.set(0.5, 0); // below the dot: planet labels are above
      dot.add(label);
      this.events.add(dot);
    }
    this.group.add(this.full, this.flown, this.tip, this.marker, this.events);
    if (this.missed) this.addMissLine();
  }

  // After the planned arrival: from the spacecraft to Mars, with the distance.
  addMissLine() {
    const geometry = new LineGeometry();
    geometry.setPositions([0, 0, 0, 0, 0, 0]);
    this.miss = new Line2(geometry, new LineMaterial({ color: MISS_COLOR, linewidth: 2 }));
    this.miss.frustumCulled = false; // the points change every frame
    this.missLabel = makeLabel("", "miss");
    this.missLabel.center.set(1, 0.5); // to the left of the line
    setLabelGap(this.missLabel, 8);
    this.group.add(this.miss, this.missLabel);
  }

  fitMissLine(mars) {
    const on = this.selected && this.path !== null && this.time >= this.arrival - 1e-3;
    this.miss.visible = this.missLabel.visible = on;
    if (!on) return;
    this.miss.geometry.setPositions([...this.path.toArray(), ...mars.position.toArray()]);
    this.missLabel.position.lerpVectors(this.path, mars.position, 0.5);
    const distance = (this.path.distanceTo(mars.position) / UNIT) * AU_MKM;
    setLabelText(this.missLabel, `промах ${formatNumber(distance, 1)} млн км`);
  }

  update(time) {
    this.time = time;
    const samples = samplesUpTo(this.data.t, time);
    const segments = Math.max(0, samples - 1);
    this.flown.geometry.instanceCount = segments;
    this.flown.visible = segments > 0;
    const p = positionAt(this.data, time);
    this.path = p && toScene(p); // the marker is placed in fitToView
    this.tip.visible = p !== null;
    if (p) {
      const last = toScene(this.data.xyz[samples - 1]);
      this.tip.geometry.setPositions([...last.toArray(), ...this.path.toArray()]);
    }
    this.marker.rotation.z += 0.02;
  }

  // Marker and event dots keep a constant size on screen; the marker and the labels stay
  // off the planets, which are drawn larger than they are. planets: {earth, mars}.
  fitToView(camera, height, target, planets) {
    const unit = (p) => worldPerPixel(camera, p, height);
    const fit = (obj, px) => obj.scale.setScalar(px * unit(obj.position));
    const bodies = [planets.earth, planets.mars];

    // dashes of about the same length on screen at any zoom (in steps, not to crawl)
    this.full.material.dashScale = 2 ** Math.round(Math.log2(DASH_UNIT / unit(target)));

    // before launch and after arrival the spacecraft waits next to the planet
    const parked = this.time < this.data.t[0] ? planets.earth : planets.mars;
    this.marker.visible = this.path !== null || this.selected;
    const p = this.marker.position.copy(this.path ?? parked.position);
    for (const planet of bodies) {
      const gap = planet.mesh.scale.x * 1.15 + MARKER_PX * unit(planet.position);
      const offset = p.clone().sub(planet.position);
      const distance = offset.length();
      if (distance >= gap) continue;
      // at the centre: to the right on the screen
      if (distance < 1e-6 * gap) offset.setFromMatrixColumn(camera.matrixWorld, 0);
      p.copy(planet.position).add(offset.setLength(gap));
    }
    if (this.missed) this.fitMissLine(planets.mars);
    fit(this.marker, MARKER_PX);
    setLabelGap(this.label, MARKER_PX);

    for (const dot of this.events.children) {
      fit(dot, EVENT_PX);
      let gap = EVENT_PX;
      for (const planet of bodies) {
        const r = planet.mesh.scale.x;
        if (planet.position.distanceTo(dot.position) < r) gap = Math.max(gap, r / unit(dot.position));
      }
      setLabelGap(dot.children[0], gap);
    }
  }

  setSelected(selected) {
    const width = selected ? WIDTH_PX.selected : WIDTH_PX.other;
    this.selected = selected;
    this.full.material.linewidth = width * 0.6;
    this.flown.material.linewidth = width;
    this.full.material.opacity = selected ? 0.75 : 0.25;
    this.flown.material.opacity = selected ? 1 : 0.4;
    this.marker.children[0].visible = selected; // glow
    this.events.visible = selected;
    this.label.visible = selected;
  }

  dispose() {
    disposeGroup(this.group);
  }

  get position() {
    return this.marker.position;
  }

  set visible(v) {
    this.group.visible = v;
  }
}
