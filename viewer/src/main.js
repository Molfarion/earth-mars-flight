// Entry point: load the data, build the scene, run the animation loop.

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { CSS2DRenderer } from "three/addons/renderers/CSS2DRenderer.js";
import { dateAt, formatDate, loadScene, positionAt } from "./data.js";
import { buildScene, UNIT } from "./scene.js";
import { Timeline } from "./timeline.js";
import { Trajectory } from "./trajectories.js";
import { buildTrajectoryList, showInfo, showLive } from "./ui.js";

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
  labels.domElement.style.position = "absolute";
  labels.domElement.style.top = "0";
  labels.domElement.style.pointerEvents = "none";
  container.append(labels.domElement);

  const camera = new THREE.PerspectiveCamera(45, 1, 1e-5, 1e4);
  camera.up.set(0, 0, 1); // ecliptic north up
  camera.position.set(0, -2.6 * UNIT, 1.6 * UNIT);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;

  const { scene, sets, context } = buildScene(container, data);
  const trajectories = data.trajectories.map((tr) => new Trajectory(tr));
  for (const tr of trajectories) scene.add(tr.group);

  // --- state -----------------------------------------------------------
  let selected = trajectories.find((tr) => tr.data.id === "v3-baseline") ?? trajectories[0];
  let focus = "sun";
  let zoomTo = null; // camera distance the view is easing to (null: user controls the zoom)
  const homeDistance = camera.position.length(); // the initial view of the whole system
  const CRAFT_DISTANCE = 0.15 * UNIT; // the spacecraft has no size: show ~0.1 AU around it

  function select(id) {
    selected = trajectories.find((tr) => tr.data.id === id);
    const eph = selected.data.eph;
    for (const [key, set] of Object.entries(sets)) {
      for (const planet of Object.values(set)) planet.visible = key === eph;
    }
    for (const tr of trajectories) {
      tr.visible = tr.data.eph === eph;
      tr.setSelected(tr === selected);
    }
    $("eph-note").textContent = `Земля й Марс: ${data.ephemerides[eph].label}`;
    showInfo($("info"), selected.data);
    update(timeline.time);
  }

  function update(time) {
    const set = sets[selected.data.eph];
    for (const planet of [...Object.values(set), ...context]) planet.update(time);
    for (const tr of trajectories) tr.update(time);
    $("date").textContent = formatDate(dateAt(data, time));
    showLive($("live"), {
      date: formatDate(dateAt(data, time)),
      time,
      trajectory: selected.data,
      craft: positionAt(selected.data, time),
      earth: positionAt(set.earth.body, time),
      mars: positionAt(set.mars.body, time),
    });
  }

  const timeline = new Timeline(data.meta.t_end, {
    play: $("play"),
    speed: $("speed"),
    slider: $("slider"),
    onChange: update,
  });

  // --- panel -----------------------------------------------------------
  buildTrajectoryList($("trajectories"), data.trajectories, selected.data.id, select);
  for (const button of $("focus").querySelectorAll("button")) {
    button.addEventListener("click", () => {
      focus = button.dataset.focus;
      for (const b of $("focus").querySelectorAll("button")) b.classList.toggle("active", b === button);
      zoomTo = focusDistance();
    });
  }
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
    return homeDistance;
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
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  window.addEventListener("resize", resize);
  resize();

  // start a little before the earliest departure
  const firstStart = Math.min(...data.trajectories.map((tr) => tr.t[0]));
  select(selected.data.id);
  timeline.set(Math.max(0, firstStart - 10));

  const clock = new THREE.Clock();
  renderer.setAnimationLoop(() => {
    const dt = clock.getDelta();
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
    for (const tr of trajectories) tr.fitToView(camera, homeDistance);
    renderer.render(scene, camera);
    labels.render(scene, camera);
  });
}

main().catch(showError);
