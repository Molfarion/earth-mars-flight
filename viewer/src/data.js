// Loading scene.json (format: src/marsflight/viewer_export.py) and interpolation.

export const SCHEMA = 1;

export async function loadScene(url = "data/scene.json") {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`не вдалося завантажити ${url} (${response.status})`);
  }
  const scene = await response.json();
  if (scene.meta?.schema !== SCHEMA) {
    throw new Error(`схема даних ${scene.meta?.schema}, переглядач очікує ${SCHEMA}`);
  }
  scene.epoch0 = new Date(scene.meta.epoch0 + "Z");
  return scene;
}

// Index i with t[i] <= time < t[i + 1] (binary search), or -1 outside [t0, tN].
function bracket(t, time) {
  if (time < t[0] || time > t[t.length - 1]) return -1;
  let lo = 0;
  let hi = t.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (t[mid] <= time) lo = mid;
    else hi = mid;
  }
  return lo;
}

// Linear interpolation of [x, y, z] samples at time (days). Outside the series:
// series.at(time) if there is one (planets: analytic ephemeris), else null.
export function positionAt(series, time) {
  const i = bracket(series.t, time);
  if (i < 0) return series.at ? series.at(time) : null;
  if (i === series.t.length - 1) return series.xyz[i].slice();
  const w = (time - series.t[i]) / (series.t[i + 1] - series.t[i]);
  const a = series.xyz[i];
  const b = series.xyz[i + 1];
  return [a[0] + w * (b[0] - a[0]), a[1] + w * (b[1] - a[1]), a[2] + w * (b[2] - a[2])];
}

// Linear interpolation of a scalar series (e.g. speed); null outside.
export function valueAt(t, values, time) {
  const i = bracket(t, time);
  if (i < 0) return null;
  if (i === t.length - 1) return values[i];
  const w = (time - t[i]) / (t[i + 1] - t[i]);
  return values[i] + w * (values[i + 1] - values[i]);
}

// Number of samples with t <= time (for drawing the flown part of a path).
export function samplesUpTo(t, time) {
  if (time < t[0]) return 0;
  if (time >= t[t.length - 1]) return t.length;
  return bracket(t, time) + 1;
}

export function dateAt(scene, time) {
  return new Date(scene.epoch0.getTime() + time * 86400e3);
}

export function formatDate(date) {
  const dd = String(date.getUTCDate()).padStart(2, "0");
  const mm = String(date.getUTCMonth() + 1).padStart(2, "0");
  return `${dd}.${mm}.${date.getUTCFullYear()}`;
}

export function formatNumber(x, digits) {
  return x.toFixed(digits).replace(".", ",").replace("-", "−");
}
