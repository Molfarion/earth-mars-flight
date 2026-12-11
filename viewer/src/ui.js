// Side panel: trajectory choice, flight parameters, live values.

import { formatNumber, valueAt } from "./data.js";
import { setMath } from "./math.js";
import { impulses } from "./physics.js";

const AU_MKM = 149.5978707; // million km per AU
const AU_LIGHT_MIN = 499.004784 / 60; // light time, minutes per AU
const ISP = 450; // s, hydrogen-oxygen engine
const G0 = 9.80665e-3; // km/s^2
const ON_TIMELINE = ["Старт", "Прибуття"]; // the dates are on the timeline

export function rows(table, entries) {
  table.replaceChildren(
    ...entries.map(([name, value]) => {
      const tr = document.createElement("tr");
      const a = document.createElement("td");
      const b = document.createElement("td");
      setMath(a, name);
      setMath(b, value);
      tr.append(a, b);
      return tr;
    }),
  );
}

export function buildTrajectoryList(container, trajectories, selectedId, onSelect) {
  container.replaceChildren(
    ...trajectories.map((tr) => {
      const label = document.createElement("label");
      const input = document.createElement("input");
      input.type = "radio";
      input.name = "trajectory";
      input.value = tr.id;
      input.checked = tr.id === selectedId;
      input.addEventListener("change", () => onSelect(tr.id));
      const swatch = document.createElement("span");
      swatch.className = "swatch";
      swatch.style.background = tr.color;
      const text = document.createElement("span");
      text.textContent = tr.label;
      label.append(input, swatch, text);
      return label;
    }),
  );
}

// Cost and duration of a flight; the cost from v_inf, as in the model.
function summary({ v_inf, t, launch }) {
  const { dep, arr } = impulses(v_inf);
  return { dv: dep + arr, days: t[t.length - 1] - launch };
}

const signed = (x, digits) => (x < 0 ? "−" : "+") + formatNumber(Math.abs(x), digits);

// optimum: the flight to compare with (only those of the same planets' orbits).
export function showInfo(table, trajectory, optimum) {
  const entries = Object.entries(trajectory.info).filter(([name]) => !ON_TIMELINE.includes(name));
  if (trajectory.v_inf) {
    const missed = !trajectory.v_inf.arr;
    const flight = missed ? null : summary(trajectory);
    const speed = Math.hypot(...trajectory.v_inf.dep);
    if (flight && trajectory !== optimum && trajectory.eph === optimum.eph && optimum.v_inf) {
      const best = summary(optimum);
      const dv = signed(flight.dv - best.dv, 2);
      const days = signed(flight.days - best.days, 0);
      entries.push(["Проти оптимуму", `${dv} км/с, ${days} діб`]);
    }
    entries.push([
      "v∞ і C₃ старту",
      `${formatNumber(speed, 2)} км/с; ${formatNumber(speed ** 2, 1)} км²/с²`,
    ]);
    if (flight) {
      // Tsiolkovsky: one stage, without the mass of the tanks
      const fuel = 1 - Math.exp(-flight.dv / (ISP * G0));
      entries.push([`Паливо (Iпит ${ISP} с)`, `≈ ${formatNumber(100 * fuel, 0)} % маси`]);
    }
  }
  rows(table, entries);
}

// Distances in AU between scene-independent [x, y, z] arrays.
function distance(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

export function showLive(table, { time, trajectory, launch, arrival, phi, craft, earth, mars }) {
  const entries = [];
  const t = trajectory.t;
  const signal = (from) =>
    entries.push(["Сигнал до Землі", `${formatNumber(distance(from, earth) * AU_LIGHT_MIN, 1)} хв`]);
  if (craft) {
    const speed = valueAt(t, trajectory.speed, time);
    entries.push(
      ["День польоту", formatNumber(time - launch, 1)],
      ["Швидкість КА", `${formatNumber(speed, 2)} км/с`],
      ["До Сонця", `${formatNumber(Math.hypot(...craft), 3)} а.о.`],
      ["До Землі", `${formatNumber(distance(craft, earth) * AU_MKM, 1)} млн км`],
      ["До Марса", `${formatNumber(distance(craft, mars) * AU_MKM, 1)} млн км`],
    );
    signal(craft);
    if (time <= arrival) entries.push(["До прибуття", `${formatNumber(arrival - time, 1)} діб`]);
    else entries.push(["Після дати прибуття", `${formatNumber(time - arrival, 1)} діб`]);
  } else if (time < launch) {
    entries.push(["До старту", `${formatNumber(launch - time, 1)} діб`]);
  } else if (time < t[0]) {
    entries.push(["КА", "у сфері дії Землі"]);
  } else {
    entries.push(["Політ завершено", "КА біля Марса"]);
    signal(mars);
  }
  entries.push(["Фазовий кут φ", `${formatNumber(phi, 1)}°`]);
  rows(table, entries);
}
