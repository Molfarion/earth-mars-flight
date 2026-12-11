// Model V3 in JavaScript: Standish ephemeris, Lambert's problem, patched conics.
// A port of src/marsflight (ephemeris/standish.py, lambert.py, conics.py) so that the
// planner can compute any transfer in the browser; tests/test_viewer_physics.py checks
// it against the Python package. No imports: runs in a browser and in Node.
//
// Units: km, s, km/s; dates are Julian dates (TDB), times of flight in days.

export const AU = 149597870.7;
export const DAY = 86400;
const DEG = Math.PI / 180;
const MU_SUN = 132712440041.27942;
export const MU_EARTH = 398600.435507;
export const MU_MARS = 42828.375816;
export const R_PARK = 6378.137 + 200; // circular parking orbit at Earth
export const R_TARGET = 3396.19 + 400; // circular orbit at Mars

// Standish's Table 1 (1800-2050): [q0, rate per century] for a [AU], e, I, L, varpi, Omega [deg]
const ELEMENTS = {
  mercury: [
    [0.38709927, 0.20563593, 7.00497902, 252.2503235, 77.45779628, 48.33076593],
    [0.00000037, 0.00001906, -0.00594749, 149472.67411175, 0.16047689, -0.12534081],
  ],
  venus: [
    [0.72333566, 0.00677672, 3.39467605, 181.9790995, 131.60246718, 76.67984255],
    [0.0000039, -0.00004107, -0.0007889, 58517.81538729, 0.00268329, -0.27769418],
  ],
  earth: [
    [1.00000261, 0.01671123, -0.00001531, 100.46457166, 102.93768193, 0.0],
    [0.00000562, -0.00004392, -0.01294668, 35999.37244981, 0.32327364, 0.0],
  ],
  mars: [
    [1.52371034, 0.0933941, 1.84969142, -4.55343205, -23.94362959, 49.55953891],
    [0.00001847, 0.00007882, -0.00813131, 19140.30268499, 0.44441088, -0.29257343],
  ],
  jupiter: [
    [5.202887, 0.04838624, 1.30439695, 34.39644051, 14.72847983, 100.47390909],
    [-0.00011607, -0.00013253, -0.00183714, 3034.74612775, 0.21252668, 0.20469106],
  ],
};
// Limits of the planner, inside the table's: 01.01.2000 - 01.01.2051
export const JD_MIN = 2451544.5;
export const JD_MAX = 2470172.5;

const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (a) => Math.sqrt(dot(a, a));
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
// p a + q b
const combine = (p, a, q, b) => [p * a[0] + q * b[0], p * a[1] + q * b[1], p * a[2] + q * b[2]];

// --- ephemeris -------------------------------------------------------------

// Heliocentric position, km, J2000 ecliptic.
export function position(body, jd) {
  const [q0, rate] = ELEMENTS[body];
  const T = (jd - 2451545) / 36525;
  const [a, e, I, L, varpi, Omega] = q0.map((q, k) => q + rate[k] * T);
  const M = ((L - varpi) % 360) * DEG;
  let E = M + e * Math.sin(M);
  for (let k = 0; k < 20; k++) {
    const step = (E - e * Math.sin(E) - M) / (1 - e * Math.cos(E));
    E -= step;
    if (Math.abs(step) < 1e-14) break;
  }
  const x = a * AU * (Math.cos(E) - e);
  const y = a * AU * Math.sqrt(1 - e * e) * Math.sin(E);
  const w = (varpi - Omega) * DEG;
  const [cw, sw] = [Math.cos(w), Math.sin(w)];
  const [cO, sO] = [Math.cos(Omega * DEG), Math.sin(Omega * DEG)];
  const [cI, sI] = [Math.cos(I * DEG), Math.sin(I * DEG)];
  return [
    (cO * cw - sO * sw * cI) * x + (-cO * sw - sO * cw * cI) * y,
    (sO * cw + cO * sw * cI) * x + (-sO * sw + cO * cw * cI) * y,
    sw * sI * x + cw * sI * y,
  ];
}

// Velocity, km/s: central difference over +-1 h (truncation error ~1e-6 km/s).
export function velocity(body, jd) {
  const h = 1 / 24;
  const w = 1 / (2 * h * DAY);
  return combine(w, position(body, jd + h), -w, position(body, jd - h));
}

// --- two-body problem --------------------------------------------------------

function stumpffC(z) {
  if (Math.abs(z) < 1e-3) return 1 / 2 - z / 24 + (z * z) / 720;
  return z > 0 ? (1 - Math.cos(Math.sqrt(z))) / z : (Math.cosh(Math.sqrt(-z)) - 1) / -z;
}

function stumpffS(z) {
  if (Math.abs(z) < 1e-3) return 1 / 6 - z / 120 + (z * z) / 5040;
  const s = Math.sqrt(Math.abs(z));
  return z > 0 ? (s - Math.sin(s)) / (s * s * s) : (Math.sinh(s) - s) / (s * s * s);
}

// Prograde transfer angle in [0, 2 pi).
export function transferAngle(r1, r2) {
  const c = [
    r1[1] * r2[2] - r1[2] * r2[1],
    r1[2] * r2[0] - r1[0] * r2[2],
    r1[0] * r2[1] - r1[1] * r2[0],
  ];
  const theta = Math.atan2(norm(c), dot(r1, r2));
  return c[2] < 0 ? 2 * Math.PI - theta : theta;
}

const Z_MAX = 4 * Math.PI ** 2 * (1 - 1e-6);

// Single-revolution prograde Lambert arc; seconds = time of flight. null: no solution.
export function lambert(r1, r2, seconds) {
  const [n1, n2] = [norm(r1), norm(r2)];
  const theta = transferAngle(r1, r2);
  if (Math.abs(Math.sin(theta)) < 1e-10) return null; // the plane is undefined
  const A = Math.sin(theta) * Math.sqrt((n1 * n2) / (1 - Math.cos(theta)));
  const target = Math.sqrt(MU_SUN) * seconds;
  let y = 0;
  // time equation; y < 0 (only for A > 0, z too low) counts as "too short"
  const F = (z) => {
    const C = stumpffC(z);
    const S = stumpffS(z);
    y = n1 + n2 + (A * (z * S - 1)) / Math.sqrt(C);
    if (y < 0) return -Infinity;
    return (y / C) ** 1.5 * S + A * Math.sqrt(y) - target;
  };
  let lo = -4 * Math.PI ** 2;
  let hi = Z_MAX;
  if (!(F(hi) > 0)) return null;
  for (let k = 0; F(lo) > 0; k++) {
    if (k > 20) return null;
    lo *= 2;
  }
  for (let k = 0; k < 70 && hi - lo > 1e-14 * Math.max(1, Math.abs(lo)); k++) {
    const mid = (lo + hi) / 2;
    if (F(mid) < 0) lo = mid;
    else hi = mid;
  }
  F(hi); // sets y
  const g = A * Math.sqrt(y / MU_SUN);
  return {
    v1: combine(1 / g, r2, -(1 - y / n1) / g, r1),
    v2: combine((1 - y / n2) / g, r2, -1 / g, r1),
    theta,
  };
}

// State after the given time, universal variables.
export function propagate(r0, v0, seconds) {
  if (seconds === 0) return { r: r0.slice(), v: v0.slice() };
  const root = Math.sqrt(MU_SUN);
  const n0 = norm(r0);
  const radial = dot(r0, v0) / root;
  const alpha = 2 / n0 - dot(v0, v0) / MU_SUN;
  let x = root * Math.abs(alpha) * seconds;
  for (let k = 0; k < 100; k++) {
    const z = alpha * x * x;
    const C = stumpffC(z);
    const S = stumpffS(z);
    const f = radial * x * x * C + (1 - alpha * n0) * x ** 3 * S + n0 * x - root * seconds;
    const df = radial * x * (1 - z * S) + (1 - alpha * n0) * x * x * C + n0;
    const step = f / df;
    x -= step;
    if (Math.abs(step) < 1e-9 * Math.max(1, Math.abs(x))) break;
  }
  const z = alpha * x * x;
  const C = stumpffC(z);
  const S = stumpffS(z);
  const r = combine(1 - (x * x * C) / n0, r0, seconds - (x ** 3 * S) / root, v0);
  const n = norm(r);
  const v = combine((root / (n * n0)) * (z * x * S - x), r0, 1 - (x * x * C) / n, v0);
  return { r, v };
}

// --- transfers ---------------------------------------------------------------

const impulse = (vInf, mu, r) => Math.sqrt(vInf * vInf + (2 * mu) / r) - Math.sqrt(mu / r);

// The impulses, km/s, for the excess velocity vectors at Earth and Mars.
export function impulses({ dep, arr }) {
  return { dep: impulse(norm(dep), MU_EARTH, R_PARK), arr: impulse(norm(arr), MU_MARS, R_TARGET) };
}

// Two-impulse Earth -> Mars transfer: departure jd, time of flight days; null if impossible.
export function transfer(jd, days) {
  if (!(days > 0) || jd < JD_MIN || jd + days > JD_MAX) return null;
  const r1 = position("earth", jd);
  const r2 = position("mars", jd + days);
  const arc = lambert(r1, r2, days * DAY);
  if (!arc) return null;
  const vInfDep = sub(arc.v1, velocity("earth", jd));
  const vInfArr = sub(arc.v2, velocity("mars", jd + days));
  const { dep: dvDep, arr: dvArr } = impulses({ dep: vInfDep, arr: vInfArr });
  const { v1, theta } = arc;
  return { jd, days, r1, v1, theta, vInfDep, vInfArr, dvDep, dvArr, dv: dvDep + dvArr };
}

export function cost(jd, days) {
  return transfer(jd, days)?.dv ?? Infinity;
}

// Planetocentric hyperbola with periapsis radius rp: eccentricity e, aiming distance b and
// the state at a time from periapsis (s): x towards periapsis, y along the motion there.
export function hyperbola(mu, rp, vInf) {
  const a = mu / vInf ** 2;
  const e = 1 + rp / a;
  const b = a * Math.sqrt(e * e - 1);
  const n = Math.sqrt(mu / a ** 3);
  const at = (seconds) => {
    const M = n * seconds;
    let H = Math.asinh(M / (e - 1)); // on the far side of the root: Newton is safe
    for (let k = 0; k < 100; k++) {
      const step = (e * Math.sinh(H) - H - M) / (e * Math.cosh(H) - 1);
      H -= step;
      if (Math.abs(step) < 1e-13) break;
    }
    const x = a * (e - Math.cosh(H));
    const y = b * Math.sinh(H);
    return { x, y, speed: Math.sqrt(vInf ** 2 + (2 * mu) / Math.hypot(x, y)) };
  };
  return { e, b, at };
}

// --- search ------------------------------------------------------------------

export const DT_MIN = 100;
export const DT_MAX = 450;

const linspace = (a, b, n) => Array.from({ length: n }, (_, k) => a + ((b - a) * k) / (n - 1));

// dv on a grid: rows of days, columns of jd (a porkchop map); Infinity where impossible.
export function porkchop(jdFrom, jdTo, nJd, nDays) {
  const jds = linspace(jdFrom, jdTo, nJd);
  const days = linspace(DT_MIN, DT_MAX, nDays);
  return { jds, days, dv: days.map((d) => Float64Array.from(jds, (jd) => cost(jd, d))) };
}

const DIRECTIONS = [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1], [-1, 1], [-1, -1]];

// Cheapest transfer of a range of dates: coarse grid, then a compass search.
export function optimum(jdFrom, jdTo) {
  let best = { jd: jdFrom, days: DT_MIN, dv: Infinity };
  for (let jd = jdFrom; jd <= jdTo; jd += 4) {
    for (let days = DT_MIN; days <= DT_MAX; days += 6) {
      const dv = cost(jd, days);
      if (dv < best.dv) best = { jd, days, dv };
    }
  }
  for (let h = 4; h > 1e-3; ) {
    let moved = false;
    for (const [p, q] of DIRECTIONS) {
      const jd = Math.min(jdTo, Math.max(jdFrom, best.jd + p * h));
      const days = Math.min(DT_MAX, Math.max(DT_MIN, best.days + q * h));
      const dv = cost(jd, days);
      if (dv < best.dv) {
        best = { jd, days, dv };
        moved = true;
      }
    }
    if (!moved) h /= 2;
  }
  return best;
}

// Cheapest time of flight for a date (the curve may have two minima: types I and II).
export function bestDays(jd) {
  let best = { days: DT_MIN, dv: Infinity };
  for (let h = 2, from = DT_MIN, to = DT_MAX; h > 1e-3; h /= 10) {
    for (let days = from; days <= to; days += h) {
      const dv = cost(jd, days);
      if (dv < best.dv) best = { days, dv };
    }
    from = Math.max(DT_MIN, best.days - h);
    to = Math.min(DT_MAX, best.days + h);
  }
  return best;
}

// Launch windows come every synodic period; the mean (circular-orbit) dates are only
// the centres of the search: the real optimum may be weeks away.
const MEAN_WINDOW_JD = 2461360; // 15.11.2026
export const SYNODIC = 779.9;
export const SEARCH = 200; // days on each side of the mean date

export function windowCentres() {
  const centres = [];
  for (let jd = MEAN_WINDOW_JD; jd + SEARCH + DT_MAX < JD_MAX; jd += SYNODIC) centres.push(jd);
  return centres;
}
