"""Scene for the 3-D viewer: the Python -> JavaScript data contract (PLAN.md §5.3).

The viewer only draws: every position comes from here. Lengths are in AU,
times in days from ``meta.epoch0`` (UTC ~ TDB at this scale), heliocentric
J2000 ecliptic axes.

Scene layout (``validate_scene`` checks it):

    meta:          schema, epoch0 (ISO), t_end (days), frame, units
    ephemerides:   {key: {label, bodies: [body]}}  -- Earth and Mars of one model:
                   "circular" (V1) or "standish" (V3); a trajectory names its key
    context:       [body]  -- other planets, drawn for orientation (DE440, optional)
    trajectories:  [{id, model, label, eph, color, launch, t, xyz, speed, events, info}]

    body:          {name, label, radius_km, color, orbit: [[x, y, z]], t: [..], xyz: [[..]]}
    launch:        day of the departure impulse (a path may start later)
    v_inf:         {dep: [x, y, z], arr: [x, y, z]}, km/s; optional, for the close-ups
    planned_arrival: optional, only of a flight that misses Mars (no v_inf.arr then)
    events:        [{t, name}]; info: {name: text} for the side panel

Positions between samples are interpolated linearly by the viewer, so tracks
are sampled every day and trajectories every half day.
"""

import json
import math
from collections.abc import Iterable, Sequence
from datetime import datetime
from pathlib import Path

import numpy as np

from marsflight.constants import AU, DAY, MU_SUN, RADIUS
from marsflight.timeutil import datetime_from_t, t_from_datetime

SCHEMA = 1
DIGITS = 7  # AU: 1e-7 AU = 15 km
LABELS = {
    "mercury": "Меркурій",
    "venus": "Венера",
    "earth": "Земля",
    "mars": "Марс",
    "jupiter": "Юпітер",
    "saturn": "Сатурн",
}
COLORS = {
    "mercury": "#9a9a9a",
    "venus": "#e3c07b",
    "earth": "#257de0",
    "mars": "#f47230",
    "jupiter": "#c9a27a",
    "saturn": "#e0cf9a",
}


def _round(a, digits: int = DIGITS) -> list:
    return np.round(np.asarray(a, dtype=float), digits).tolist()


def orbital_period(r, v, mu: float = MU_SUN) -> float:
    """Period of the osculating ellipse of a heliocentric state, s."""
    energy = v @ v / 2 - mu / np.linalg.norm(r)
    a = -mu / (2 * energy)
    return 2 * np.pi * np.sqrt(a**3 / mu)


def body_entry(eph, name: str, epoch0: float, times: np.ndarray) -> dict:
    """A planet: track at the given times (s past J2000) and one full orbit for the line."""
    r, _ = eph.state(name, times)
    r0, v0 = eph.state(name, times[0])
    period = orbital_period(r0, v0)
    orbit, _ = eph.state(name, times[0] + np.linspace(0.0, period, 361))
    return {
        "name": name,
        "label": LABELS.get(name, name),
        "radius_km": RADIUS[name],
        "color": COLORS.get(name, "#cccccc"),
        "orbit": _round(orbit / AU, 5),
        "t": _round((times - epoch0) / DAY, 4),
        "xyz": _round(r / AU),
    }


def trajectory_entry(
    id: str,
    model: str,
    label: str,
    eph_key: str,
    epoch0: float,
    times: np.ndarray,
    positions: np.ndarray,
    velocities: np.ndarray,
    events: Iterable[tuple[float, str]] = (),
    info: dict[str, str] | None = None,
    color: str = "#ffffff",
    launch: float | None = None,
    v_inf: tuple[np.ndarray, np.ndarray] | None = None,
    planned_arrival: float | None = None,
) -> dict:
    """A spacecraft path: times (s past J2000), positions (km) and velocities (km/s), (N, 3).

    launch: time of the departure impulse (default: the first sample).
    v_inf: excess velocities at Earth and Mars, km/s, for the close-ups of the impulses.
    planned_arrival: for a flight that misses Mars, the time of the meeting that fails.
    """
    entry = {
        "id": id,
        "model": model,
        "label": label,
        "eph": eph_key,
        "color": color,
        "launch": round(((times[0] if launch is None else launch) - epoch0) / DAY, 4),
        "t": _round((np.asarray(times) - epoch0) / DAY, 4),
        "xyz": _round(np.asarray(positions) / AU),
        "speed": _round(np.linalg.norm(velocities, axis=1), 4),
        "events": [{"t": round((t - epoch0) / DAY, 4), "name": n} for t, n in events],
        "info": dict(info or {}),
    }
    if v_inf is not None:
        entry["v_inf"] = {"dep": _round(v_inf[0]), "arr": _round(v_inf[1])}
    if planned_arrival is not None:
        entry["planned_arrival"] = round((planned_arrival - epoch0) / DAY, 4)
        if v_inf is not None:
            del entry["v_inf"]["arr"]  # there is no capture
    return entry


def build_scene(
    epoch0: datetime,
    t_end: datetime,
    ephemerides: dict[str, dict],
    trajectories: Sequence[dict],
    context: Sequence[dict] = (),
) -> dict:
    """Assemble and validate a scene; ephemerides: {key: {label, bodies}}."""
    t0 = t_from_datetime(epoch0)
    scene = {
        "meta": {
            "schema": SCHEMA,
            "epoch0": datetime_from_t(t0).strftime("%Y-%m-%dT%H:%M:%S"),
            "t_end": round((t_from_datetime(t_end) - t0) / DAY, 4),
            "frame": "ECLIPJ2000, heliocentric",
            "units": {"length": "AU", "time": "day", "speed": "km/s"},
        },
        "ephemerides": ephemerides,
        "context": list(context),
        "trajectories": list(trajectories),
    }
    validate_scene(scene)
    return scene


# ---------------------------------------------------------------------------
# Validation: the contract the viewer relies on
# ---------------------------------------------------------------------------


def _check_series(where: str, t, xyz, problems: list[str], extra=None) -> None:
    if len(t) < 2:
        problems.append(f"{where}: fewer than 2 samples")
        return
    if len(xyz) != len(t) or (extra is not None and len(extra) != len(t)):
        problems.append(f"{where}: lengths differ")
    if any(b <= a for a, b in zip(t, t[1:], strict=False)):
        problems.append(f"{where}: times not increasing")
    if any(len(p) != 3 or not all(math.isfinite(c) for c in p) for p in xyz):
        problems.append(f"{where}: positions must be finite [x, y, z]")


def _check_body(where: str, body: dict, problems: list[str]) -> None:
    for key in ("name", "label", "radius_km", "color", "orbit", "t", "xyz"):
        if key not in body:
            problems.append(f"{where}: missing {key}")
            return
    _check_series(where, body["t"], body["xyz"], problems)


def validate_scene(scene: dict) -> None:
    """Raise ValueError listing every violation of the contract."""
    problems: list[str] = []
    for key in ("meta", "ephemerides", "context", "trajectories"):
        if key not in scene:
            problems.append(f"missing {key}")
    if problems:
        raise ValueError("; ".join(problems))

    meta = scene["meta"]
    if meta.get("schema") != SCHEMA:
        problems.append(f"schema must be {SCHEMA}")
    if meta.get("units", {}).get("length") != "AU" or meta.get("units", {}).get("time") != "day":
        problems.append("units must be AU and day")

    for key, eph in scene["ephemerides"].items():
        names = {b.get("name") for b in eph.get("bodies", [])}
        if not {"earth", "mars"} <= names:
            problems.append(f"ephemeris {key}: needs earth and mars")
        for b in eph.get("bodies", []):
            _check_body(f"ephemeris {key}/{b.get('name')}", b, problems)
    for b in scene["context"]:
        _check_body(f"context/{b.get('name')}", b, problems)

    ids = [tr.get("id") for tr in scene["trajectories"]]
    if len(set(ids)) != len(ids):
        problems.append("trajectory ids must be unique")
    for tr in scene["trajectories"]:
        where = f"trajectory {tr.get('id')}"
        if tr.get("eph") not in scene["ephemerides"]:
            problems.append(f"{where}: unknown ephemeris {tr.get('eph')!r}")
        _check_series(where, tr.get("t", []), tr.get("xyz", []), problems, tr.get("speed", []))
        t = tr.get("t", [])
        for ev in tr.get("events", []):
            if t and not t[0] - 1e-6 <= ev["t"] <= t[-1] + 1e-6:
                problems.append(f"{where}: event {ev['name']!r} outside the trajectory")
    if problems:
        raise ValueError("; ".join(problems))


def write_scene(scene: dict, path: Path) -> Path:
    """Validate and write compact JSON (UTF-8)."""
    validate_scene(scene)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scene, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return path
