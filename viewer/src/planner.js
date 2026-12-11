// The planner: a dv map (porkchop) to pick a launch date and a time of flight, and a
// calendar of launch windows. It only chooses (jd, days); main.js draws the flight.

import { formatDate, formatNumber } from "./data.js";
import { phaseAngle } from "./phase.js";
import {
  AU, DAY, DT_MAX, DT_MIN, JD_MAX, JD_MIN, SEARCH, SYNODIC,
  bestDays, cost, optimum, porkchop, position, propagate, transfer, windowCentres,
} from "./physics.js";

export const PLAN_COLOR = "#ff7ad9";
const HALF_WIDTH = 110; // days shown on each side of the window's optimum
const GRID = { jd: 141, days: 106 };
const BAND = 0.5; // km/s per colour
const BUDGET = 0.3; // km/s above the optimum: the outlined launch window (as in the report)
// cheap = light, as in the report's plots
const RAMP = [
  "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e", "#0a2a58", "#081c3a",
].map((hex) => [1, 3, 5].map((k) => parseInt(hex.slice(k, k + 2), 16)));
const OUTLINE = [255, 213, 74];
const MARGIN = { left: 34, right: 8, top: 6, bottom: 20 };

const $ = (id) => document.getElementById(id);
export const jdFromMs = (ms) => ms / 86400e3 + 2440587.5;
const dateOfJd = (jd) => new Date((jd - 2440587.5) * 86400e3);

// The flight as a trajectory of the viewer (format: viewer_export.py); null if impossible.
export function plannedTrajectory(jd, days, jdEpoch) {
  const sol = transfer(jd, days);
  if (!sol) return null;
  const n = Math.ceil(days);
  const t = [];
  const xyz = [];
  const speed = [];
  for (let k = 0; k <= n; k++) {
    const tau = (days * k) / n;
    const { r, v } = propagate(sol.r1, sol.v1, tau * DAY);
    t.push(jd - jdEpoch + tau);
    xyz.push(r.map((x) => x / AU));
    speed.push(Math.hypot(...v));
  }
  const kms = (x) => `${formatNumber(x, 3)} км/с`;
  const phi = phaseAngle(position("earth", jd), position("mars", jd));
  const type = sol.theta < Math.PI ? "I" : "II";
  return {
    id: "planned",
    model: "V3",
    label: "Мій переліт (планувальник)",
    eph: "standish",
    color: PLAN_COLOR,
    launch: t[0],
    t,
    xyz,
    speed,
    v_inf: { dep: sol.vInfDep, arr: sol.vInfArr },
    events: [
      { t: t[0], name: "Старт" },
      { t: t[n], name: "Прибуття" },
    ],
    info: {
      "Старт": formatDate(dateOfJd(jd)),
      "Прибуття": formatDate(dateOfJd(jd + days)),
      "Тривалість": `${formatNumber(days, 1)} діб`,
      "Δv старту": kms(sol.dvDep),
      "Δv гальмування": kms(sol.dvArr),
      "Δv сумарне": kms(sol.dv),
      "Фазовий кут φ₀": `${formatNumber(phi, 1)}°`,
      "Кутова дальність": `${formatNumber((sol.theta * 180) / Math.PI, 1)}° (тип ${type})`,
    },
  };
}

export class Planner {
  // onChange(jd, days): the chosen flight
  constructor(onChange) {
    this.onChange = onChange;
    this.plan = null; // {jd, days}; null until the first opening
    this.maps = new Map(); // rounded centre jd -> grid
    this.calendar = [];
    this.canvas = $("map");
    this.date = $("plan-date");
    this.days = $("plan-days");
    this.date.min = dateOfJd(JD_MIN).toISOString().slice(0, 10);
    this.date.max = dateOfJd(JD_MAX - DT_MAX - 1).toISOString().slice(0, 10);
    this.days.min = DT_MIN;
    this.days.max = DT_MAX;

    this.date.addEventListener("change", () => {
      const jd = jdFromMs(this.date.valueAsNumber);
      if (Number.isFinite(jd) && this.date.checkValidity()) this.choose(jd, this.plan.days);
      else this.show(); // back to the last good date
    });
    this.days.addEventListener("input", () => this.choose(this.plan.jd, Number(this.days.value)));
    $("plan-best").addEventListener("click", () => this.choose(this.best.jd, this.best.days));
    $("plan-best-days").addEventListener("click", () =>
      this.choose(this.plan.jd, bestDays(this.plan.jd).days),
    );

    this.canvas.addEventListener("pointerdown", (e) => {
      this.canvas.setPointerCapture(e.pointerId);
      this.pick(e);
    });
    this.canvas.addEventListener("pointermove", (e) => {
      this.hover(e);
      if (e.buttons & 1) this.pick(e);
    });
    this.canvas.addEventListener("pointerleave", () => ($("map-tip").hidden = true));
  }

  // First opening: the map of the first window, then the calendar in the background.
  start(jd, days) {
    this.plan = { jd, days };
    const centre = windowCentres()[0];
    this.setMap(optimum(centre - SEARCH, centre + SEARCH));
    this.choose(jd, days);
    this.fillCalendar();
  }

  choose(jd, days) {
    this.plan = { jd, days };
    if (!this.onMap(jd)) {
      // another date: the map of its launch window, or just the dates around it
      const own = this.calendar.find((w) => Math.abs(w.jd - jd) <= HALF_WIDTH);
      this.setMap(own ?? { jd });
    }
    this.show();
    cancelAnimationFrame(this.pending);
    this.pending = requestAnimationFrame(() => this.onChange(jd, days));
  }

  // Show the current choice: fields, cost, map, calendar.
  show() {
    const { jd, days } = this.plan;
    this.date.value = dateOfJd(jd).toISOString().slice(0, 10);
    this.days.value = days;
    $("plan-days-text").textContent = `${formatNumber(days, 0)} діб`;
    const dv = cost(jd, days);
    const extra = dv - this.best.dv;
    const possible = Number.isFinite(dv);
    $("plan-dv").textContent = possible ? `${formatNumber(dv, 3)} км/с` : "переліт неможливий";
    let note = "";
    if (possible) note = extra < 0.0005 ? "оптимум вікна" : `+${formatNumber(extra, 3)} до оптимуму`;
    $("plan-extra").textContent = note;
    this.draw();
    for (const row of $("calendar").rows) {
      row.classList.toggle("active", Math.abs(Number(row.dataset.jd) - jd) <= HALF_WIDTH);
    }
  }

  // --- map -----------------------------------------------------------------

  onMap(jd) {
    return jd >= this.map.jds[0] && jd <= this.map.jds.at(-1);
  }

  // Map around a date; with {jd, days, dv} the cheapest flight is known already.
  setMap(centre) {
    const key = Math.round(centre.jd);
    if (!this.maps.has(key)) {
      this.maps.set(key, porkchop(centre.jd - HALF_WIDTH, centre.jd + HALF_WIDTH, GRID.jd, GRID.days));
    }
    this.map = this.maps.get(key);
    // otherwise search half a synodic period around: that range always holds a window
    this.best = centre.dv ? centre : optimum(centre.jd - SYNODIC / 2, centre.jd + SYNODIC / 2);
    this.image = null;
  }

  // plot rectangle and conversions, CSS px
  get frame() {
    const { clientWidth: w, clientHeight: h } = this.canvas;
    const [x0, y0] = [MARGIN.left, MARGIN.top];
    const [pw, ph] = [w - x0 - MARGIN.right, h - y0 - MARGIN.bottom];
    const [a, b] = [this.map.jds[0], this.map.jds.at(-1)];
    const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
    const range = DT_MAX - DT_MIN;
    return {
      w, h, x0, y0, pw, ph,
      x: (jd) => x0 + ((jd - a) / (b - a)) * pw,
      y: (days) => y0 + ph - ((days - DT_MIN) / range) * ph,
      jd: (x) => clamp(a + ((x - x0) / pw) * (b - a), a, b),
      days: (y) => clamp(DT_MIN + ((y0 + ph - y) / ph) * range, DT_MIN, DT_MAX),
    };
  }

  // dv between the grid nodes (bilinear); u along jd and v along days, both in [0, 1]
  sample(u, v) {
    const { dv } = this.map;
    const [p, q] = [u * (GRID.jd - 1), v * (GRID.days - 1)];
    const [j, i] = [Math.min(GRID.jd - 2, Math.floor(p)), Math.min(GRID.days - 2, Math.floor(q))];
    const [s, t] = [p - j, q - i];
    const low = (1 - s) * dv[i][j] + s * dv[i][j + 1];
    const high = (1 - s) * dv[i + 1][j] + s * dv[i + 1][j + 1];
    const value = (1 - t) * low + t * high;
    return Number.isNaN(value) ? Infinity : value; // 0 * Infinity
  }

  // The coloured map with the outline of the budget, pw x ph pixels.
  render(pw, ph) {
    const base = Math.floor(this.best.dv / BAND) * BAND;
    const values = new Float64Array(pw * ph);
    for (let y = 0; y < ph; y++) {
      for (let x = 0; x < pw; x++) values[y * pw + x] = this.sample(x / (pw - 1), 1 - y / (ph - 1));
    }
    const inside = (k) => values[k] <= this.best.dv + BUDGET;
    const image = new ImageData(pw, ph);
    for (let k = 0; k < values.length; k++) {
      const edge = inside(k) && ![k - 1, k + 1, k - pw, k + pw].every(inside);
      const band = Math.min(RAMP.length - 1, Math.max(0, Math.floor((values[k] - base) / BAND)));
      image.data.set(edge ? OUTLINE : RAMP[band], 4 * k);
      image.data[4 * k + 3] = 255;
    }
    const canvas = document.createElement("canvas");
    canvas.width = pw;
    canvas.height = ph;
    canvas.getContext("2d").putImageData(image, 0, 0);
    return canvas;
  }

  draw() {
    const f = this.frame;
    if (f.pw <= 0) return; // hidden
    const ratio = window.devicePixelRatio;
    this.canvas.width = Math.round(f.w * ratio); // also clears
    this.canvas.height = Math.round(f.h * ratio);
    const ctx = this.canvas.getContext("2d");
    ctx.scale(ratio, ratio);
    this.image ??= this.render(Math.round(f.pw), Math.round(f.ph));
    ctx.drawImage(this.image, f.x0, f.y0, f.pw, f.ph);
    this.drawAxes(ctx, f);

    if (this.onMap(this.best.jd)) {
      ctx.fillStyle = "#05070d";
      ctx.beginPath();
      ctx.arc(f.x(this.best.jd), f.y(this.best.days), 3.5, 0, 2 * Math.PI);
      ctx.fill();
    }

    const { jd, days } = this.plan;
    if (!this.onMap(jd)) return;
    ctx.strokeStyle = PLAN_COLOR;
    ctx.lineWidth = 0.7;
    ctx.beginPath();
    ctx.moveTo(f.x(jd), f.y0);
    ctx.lineTo(f.x(jd), f.y0 + f.ph);
    ctx.moveTo(f.x0, f.y(days));
    ctx.lineTo(f.x0 + f.pw, f.y(days));
    ctx.stroke();
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.arc(f.x(jd), f.y(days), 6, 0, 2 * Math.PI);
    ctx.stroke();
  }

  drawAxes(ctx, f) {
    ctx.fillStyle = "#9aa3b5";
    ctx.font = "10px Segoe UI, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let days = DT_MIN; days <= DT_MAX; days += 50) ctx.fillText(days, f.x0 - 4, f.y(days));
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const first = dateOfJd(this.map.jds[0]);
    const bottom = f.y0 + f.ph;
    for (let month = first.getUTCMonth() + 1; ; month++) {
      const date = new Date(Date.UTC(first.getUTCFullYear(), month, 1));
      const x = f.x(jdFromMs(date.getTime()));
      if (x > f.x0 + f.pw) break;
      ctx.fillRect(x, bottom, 1, 3);
      const text = date.toISOString().slice(2, 7).split("-").reverse().join("."); // mm.yy
      if (x > f.x0 + 14 && x < f.x0 + f.pw - 10) ctx.fillText(text, x, bottom + 5);
    }
  }

  // Date and time of flight under the pointer.
  point(e) {
    const box = this.canvas.getBoundingClientRect();
    const f = this.frame;
    return { jd: f.jd(e.clientX - box.left), days: f.days(e.clientY - box.top) };
  }

  pick(e) {
    const { jd, days } = this.point(e);
    this.choose(jd, days);
  }

  hover(e) {
    const { jd, days } = this.point(e);
    const dv = cost(jd, days);
    const text = Number.isFinite(dv) ? `${formatNumber(dv, 2)} км/с` : "неможливо";
    $("map-tip").hidden = false;
    $("map-tip").textContent = `${formatDate(dateOfJd(jd))}, ${formatNumber(days, 0)} діб: ${text}`;
  }

  // --- calendar --------------------------------------------------------------

  // One window per task, so that the page stays responsive.
  async fillCalendar() {
    const body = $("calendar");
    for (const centre of windowCentres()) {
      await new Promise((resolve) => setTimeout(resolve));
      const best = optimum(centre - SEARCH, centre + SEARCH);
      this.calendar.push(best);
      const row = body.insertRow();
      row.dataset.jd = best.jd;
      row.tabIndex = 0;
      const cells = [
        formatDate(dateOfJd(best.jd)),
        formatDate(dateOfJd(best.jd + best.days)),
        formatNumber(best.days, 0),
        formatNumber(best.dv, 2),
      ];
      for (const text of cells) row.insertCell().textContent = text;
      const open = () => {
        this.setMap(best);
        this.choose(best.jd, best.days);
      };
      row.addEventListener("click", open);
      row.addEventListener("keydown", (e) => e.key === "Enter" && open());
    }
    const cheapest = this.calendar.reduce((a, b) => (b.dv < a.dv ? b : a));
    body.rows[this.calendar.indexOf(cheapest)].classList.add("cheapest");
    $("calendar-note").hidden = true;
    this.show();
  }
}
