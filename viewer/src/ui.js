// Side panel: trajectory choice, flight parameters, live values.

import { formatNumber, valueAt } from "./data.js";

const AU_MKM = 149.5978707; // million km per AU

function rows(table, entries) {
  table.replaceChildren(
    ...entries.map(([name, value]) => {
      const tr = document.createElement("tr");
      const a = document.createElement("td");
      const b = document.createElement("td");
      a.textContent = name;
      b.textContent = value;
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

export function showInfo(table, trajectory) {
  rows(table, Object.entries(trajectory.info));
}

// Distances in AU between scene-independent [x, y, z] arrays.
function distance(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

export function showLive(table, { date, time, trajectory, craft, earth, mars }) {
  const entries = [["Дата", date]];
  const t = trajectory.t;
  if (craft) {
    const speed = valueAt(t, trajectory.speed, time);
    entries.push(
      ["День польоту", formatNumber(time - t[0], 1)],
      ["Швидкість КА", `${formatNumber(speed, 2)} км/с`],
      ["Відстань від Сонця", `${formatNumber(Math.hypot(...craft), 3)} а.о.`],
      ["Відстань до Землі", `${formatNumber(distance(craft, earth) * AU_MKM, 1)} млн км`],
      ["Відстань до Марса", `${formatNumber(distance(craft, mars) * AU_MKM, 1)} млн км`],
    );
    const next = trajectory.events.find((ev) => ev.t > time + 1e-6);
    if (next) entries.push(["Наступна подія", `${next.name}, через ${formatNumber(next.t - time, 1)} діб`]);
  } else if (time < t[0]) {
    entries.push(["До старту", `${formatNumber(t[0] - time, 1)} діб`]);
  } else {
    entries.push(["Політ завершено", ""]);
  }
  entries.push(["Відстань Земля–Марс", `${formatNumber(distance(earth, mars) * AU_MKM, 1)} млн км`]);
  rows(table, entries);
}
