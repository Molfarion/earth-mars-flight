// Entry point: load the data, build the scene, run the animation loop.

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { CSS2DRenderer } from "three/addons/renderers/CSS2DRenderer.js";
import { dateAt, formatDate, loadScene, positionAt } from "./data.js";
import { Compass } from "./arrows.js";
import { Maneuver } from "./maneuver.js";
import { setMath } from "./math.js";
import { buildScene, UNIT } from "./scene.js";
import { PhaseAngle } from "./phase.js";
import { AU, position } from "./physics.js";
import { jdFromMs, Planner, plannedTrajectory } from "./planner.js";
import { Timeline } from "./timeline.js";
import { Trajectory } from "./trajectories.js";
import { buildTrajectoryList, rows, showInfo, showLive } from "./ui.js";

const $ = (id) => document.getElementById(id);

function showError(err) {
  const box = $("error");
  box.hidden = false;
  box.innerHTML =
    `<b>Помилка:</b> ${err.message}<br><br>Згенеруйте дані й запустіть сервер з кореня проєкту:<br>` +
    "<code>uv run python scripts/export_viewer.py</code><br>" +
    "<code>uv run python -m http.server -d viewer</code>";
  console.error(err);
}

async function main() {
  const data = await loadScene();
  const container = $("scene");

  const renderer = new THREE.WebGLRenderer({ antialias: true, logarithmicDepthBuffer: true });
  renderer.setPixelRatio(window.devicePixelRatio);
  container.append(renderer.domElement);
  const labels = new CSS2DRenderer();
  labels.domElement.className = "labels";
  container.append(labels.domElement);

  const camera = new THREE.PerspectiveCamera(45, 1, 1e-5, 1e4);
  camera.up.set(0, 0, 1); // ecliptic north up
  camera.position.set(0, -2.5 * UNIT, 3.8 * UNIT);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;

  const { scene, fitSun, sets, context } = buildScene(container, data);
  // Planets beyond the sampled dates (the planner goes to 2050): Standish's ephemeris
  const jdEpoch = jdFromMs(data.epoch0.getTime());
  for (const { body } of [...Object.values(sets.standish), ...context]) {
    body.at = (time) => position(body.name, jdEpoch + time).map((x) => x / AU);
  }

  const trajectories = data.trajectories.map((tr) => new Trajectory(tr));
  // the planner's flight, at first the same as the 2026 optimum
  const baseline = trajectories.find((tr) => tr.data.id === "v3-baseline");
  const plan = { jd: jdEpoch + baseline.launch, days: baseline.arrival - baseline.launch };
  trajectories.push(new Trajectory(plannedTrajectory(plan.jd, plan.days, jdEpoch)));
  for (const tr of trajectories) scene.add(tr.group);
  const phase = new PhaseAngle();
  scene.add(phase.group);
  const compass = new Compass();
  scene.add(compass.group);
  const maneuver = new Maneuver(
    renderer.domElement,
    container,
    { play: $("m-play"), slider: $("m-slider"), marks: $("m-marks"), time: $("m-time") },
    (entries) => rows($("live"), entries),
  );

  // --- state -----------------------------------------------------------
  let selected = baseline;
  let focus = "sun";
  let closeUp = null; // "dep" or "arr": the close-up of an impulse is on the screen
  let zoomTo = null; // camera distance the view is easing to (null: user controls the zoom)
  const overview = camera.position.length(); // the initial view of the whole system
  let free = 1; // width / height of the area between the side panels
  const homeDistance = () => overview * Math.max(1, 1 / free);
  const CRAFT_DISTANCE = 0.15 * UNIT; // the spacecraft has no size: show ~0.1 AU around it

  function select(id) {
    selected = trajectories.find((tr) => tr.data.id === id);
    if (id === "planned") timeline.setRange(selected.launch - 60, selected.arrival + 60, selected.launch);
    else timeline.setRange(0, Math.max(data.meta.t_end, selected.data.t.at(-1)), selected.launch);
    for (const input of $("trajectories").querySelectorAll("input")) input.checked = input.value === id;
    const eph = selected.data.eph;
    for (const [key, set] of Object.entries(sets)) {
      for (const planet of Object.values(set)) planet.visible = key === eph;
    }
    for (const tr of trajectories) {
      tr.visible = tr === selected || ($("show-all").checked && tr.data.eph === eph);
      tr.setSelected(tr === selected);
    }
    const arrivalName = selected.missed ? "прибуття за V1" : undefined;
    const format = (t) => formatDate(dateAt(data, t));
    timeline.mark(selected.launch, selected.arrival, selected.data.color, format, arrivalName);
    $("m-arr").disabled = selected.missed; // nothing to look at
    $("eph-note").textContent = $("eph-note").title = data.ephemerides[eph].label;
    showInfo($("info"), selected.data, baseline.data);
    update(timeline.time);
    if (closeUp) setCloseUp(closeUp);
  }

  function setCloseUp(kind) {
    const { data } = selected;
    closeUp = data.v_inf?.[kind] ? kind : null; // no arrival if the flight misses Mars
    const on = closeUp !== null;
    $("maneuver-bar").hidden = !on;
    $("view").hidden = on; // these settings are for the whole flight
    $("timeline").hidden = labels.domElement.hidden = on;
    for (const key of ["dep", "arr"]) $(`m-${key}`).classList.toggle("active", key === closeUp);
    if (on && timeline.playing) timeline.toggle();
    timeline.enabled = controls.enabled = !on;
    maneuver.active = on;
    if (!on) return update(timeline.time);

    const time = kind === "dep" ? selected.launch : selected.arrival;
    const { body } = sets[data.eph][kind === "dep" ? "earth" : "mars"];
    const at = (t) => new THREE.Vector3(...positionAt(body, t));
    maneuver.show(kind, {
      vInf: data.v_inf[kind],
      sunward: at(time).negate().normalize(),
      motion: at(time + 1).sub(at(time - 1)).normalize(),
      color: data.color,
    });
  }

  function update(time) {
    const set = sets[selected.data.eph];
    for (const planet of [...Object.values(set), ...context]) planet.update(time);
    for (const tr of trajectories) tr.update(time);
    $("date").textContent = formatDate(dateAt(data, time));
    const earth = positionAt(set.earth.body, time);
    const mars = positionAt(set.mars.body, time);
    const phi = phase.update(earth, mars, Math.abs(time - selected.launch) < 0.5);
    if (closeUp) return; // the panel shows the close-up
    showLive($("live"), {
      time,
      trajectory: selected.data,
      launch: selected.launch,
      arrival: selected.arrival,
      phi,
      craft: positionAt(selected.data, time),
      earth,
      mars,
    });
  }

  const timeline = new Timeline(data.meta.t_end, {
    play: $("play"),
    speed: $("speed"),
    slider: $("slider"),
    marks: $("marks"),
    onChange: update,
  });

  // --- panel -----------------------------------------------------------
  buildTrajectoryList($("trajectories"), trajectories.map((tr) => tr.data), selected.data.id, select);
  for (const button of $("focus").querySelectorAll("button")) {
    button.addEventListener("click", () => {
      focus = button.dataset.focus;
      for (const b of $("focus").querySelectorAll("button")) b.classList.toggle("active", b === button);
      zoomTo = focusDistance();
    });
  }
  for (const element of document.querySelectorAll("#planner h1, #planner th")) {
    setMath(element, element.textContent);
  }

  // --- planner -----------------------------------------------------------
  const planner = new Planner((jd, days) => {
    const flight = plannedTrajectory(jd, days, jdEpoch);
    if (!flight) return; // the planner shows that it is impossible
    const k = trajectories.findIndex((tr) => tr.data.id === "planned");
    trajectories[k].dispose();
    trajectories[k] = new Trajectory(flight);
    scene.add(trajectories[k].group);
    select("planned");
    timeline.jump(selected.launch);
  });
  for (const kind of ["dep", "arr"]) {
    $(`m-${kind}`).addEventListener("click", () => setCloseUp(closeUp === kind ? null : kind));
  }
  $("m-back").addEventListener("click", () => setCloseUp(null));
  $("planner-toggle").addEventListener("click", () => {
    const open = $("planner").hidden;
    $("planner").hidden = !open;
    $("planner-toggle").classList.toggle("active", open);
    resize();
    if (focus === "sun") zoomTo = homeDistance();
    if (!open) return;
    if (planner.plan) planner.show();
    else planner.start(plan.jd, plan.days);
  });

  $("show-all").addEventListener("change", () => select(selected.data.id));
  $("show-phase").addEventListener("change", (e) => (phase.group.visible = e.target.checked));
  $("to-launch").addEventListener("click", () => timeline.jump(selected.launch));
  $("to-arrival").addEventListener("click", () => timeline.jump(selected.arrival));
  controls.addEventListener("start", () => (zoomTo = null)); // the user takes over
  $("focus").querySelector('[data-focus="sun"]').classList.add("active");
  $("real-scale").addEventListener("change", (e) => {
    for (const set of Object.values(sets)) for (const p of Object.values(set)) p.setRealScale(e.target.checked);
    for (const p of context) p.setRealScale(e.target.checked);
    if (focus === "earth" || focus === "mars") zoomTo = focusDistance(); // re-frame the planet
  });

  // Camera distance for the focused body: ~12 radii for a planet as drawn (works for
  // both the enlarged and the real size), fixed for the spacecraft, whole system for the Sun.
  function focusDistance() {
    const set = sets[selected.data.eph];
    if (focus === "earth" || focus === "mars") return 12 * set[focus].radius;
    if (focus === "craft" && selected.marker.visible) return CRAFT_DISTANCE;
    return homeDistance();
  }

  function focusPoint() {
    const set = sets[selected.data.eph];
    if (focus === "earth") return set.earth.position;
    if (focus === "mars") return set.mars.position;
    if (focus === "craft" && selected.marker.visible) return selected.position;
    return new THREE.Vector3(0, 0, 0);
  }

  // --- loop --------------------------------------------------------------
  function resize() {
    const { clientWidth: w, clientHeight: h } = container;
    renderer.setSize(w, h);
    labels.setSize(w, h);
    maneuver.labels.setSize(w, h);
    // centre the picture in the area not covered by the panel and the timeline
    const right = w > 900 ? $("panel").offsetWidth + 24 : 0;
    const left = w > 900 && !$("planner").hidden ? $("planner").offsetWidth + 24 : 0;
    free = (w - left - right) / h;
    for (const cam of [camera, maneuver.camera]) {
      cam.aspect = w / h;
      cam.setViewOffset(w, h, (right - left) / 2, 40, w, h); // also updates the projection
    }
  }
  window.addEventListener("resize", resize);
  resize();

  select(selected.data.id);
  timeline.set(selected.launch); // the planets stand at the phase angle phi_0

  const clock = new THREE.Clock();
  renderer.setAnimationLoop(() => {
    const dt = clock.getDelta();
    if (closeUp) return maneuver.render(renderer, dt, container.clientHeight);
    timeline.tick(dt);
    // follow the focused body: move target and camera together
    const target = focusPoint();
    const shift = target.clone().sub(controls.target);
    controls.target.add(shift);
    camera.position.add(shift);
    // ease the distance to the focused body (exponential: same feel at any scale)
    if (zoomTo !== null) {
      const offset = camera.position.clone().sub(controls.target);
      const d = offset.length();
      const next = Math.exp(Math.log(d) + (Math.log(zoomTo) - Math.log(d)) * Math.min(1, 4 * dt));
      offset.setLength(next);
      camera.position.copy(controls.target).add(offset);
      if (Math.abs(next / zoomTo - 1) < 1e-3) zoomTo = null;
    }
    controls.update();
    const height = container.clientHeight;
    fitSun(camera, height);
    for (const set of [...Object.values(sets), context])
      for (const planet of Object.values(set)) planet.fitToView(camera, height);
    for (const tr of trajectories) tr.fitToView(camera, height, controls.target, sets[tr.data.eph]);
    compass.visible = focus === "craft" && selected.path !== null;
    if (focus === "craft" && selected.path) {
      const { earth, mars } = sets[selected.data.eph];
      const targets = { sun: new THREE.Vector3(), earth: earth.position, mars: mars.position };
      compass.update(selected.position, targets, camera, height);
    }
    renderer.render(scene, camera);
    labels.render(scene, camera);
  });
}

main().catch(showError);
