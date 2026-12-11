"""Export the scene for the 3-D viewer (viewer/data/scene.json).

Trajectories:
    V1  Hohmann transfer on circular orbits (drawn with V1's circular Earth and Mars);
    V1 (missed)  the launch of V1 among the planets on real orbits;
    V3  the 2026 optimum (type II), the best type I and a fast 180-day transfer
        (drawn with Standish's Earth and Mars).
Context planets (Mercury, Venus, Jupiter) come from DE440 if the kernel is there.

Usage:
    uv run python scripts/export_viewer.py [--out FILE]
    uv run python -m http.server -d viewer     # then open http://localhost:8000
"""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np

from marsflight import viewer_export as ve
from marsflight.constants import DAY, MU_SUN
from marsflight.ephemeris.de440 import DEFAULT_KERNEL, DE440Ephemeris
from marsflight.kepler import propagate_kepler
from marsflight.lambert import transfer_angle
from marsflight.models.v1_analytic import V1AnalyticModel
from marsflight.models.v3_patched import V3PatchedModel
from marsflight.porkchop import phase_angle
from marsflight.results import fmt_date
from marsflight.timeutil import t_from_datetime

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "viewer" / "data" / "scene.json"
EPOCH0 = datetime(2026, 8, 1)
T_END = datetime(2027, 10, 15)
TRACK_STEP = 1.0 * DAY
PATH_STEP = 0.5 * DAY
CONTEXT = ("mercury", "venus", "jupiter")
COLORS = {"v1": "#bdbdbd", "v3": "#ffd54a", "type1": "#7fc4ff", "fast": "#ff8a65"}
MISS_DAYS = 400  # how long to follow the flight that misses Mars
MISS_COLOR = "#b79cff"


def kepler_arc(sol, step: float = PATH_STEP):
    """Times, positions and velocities along a heliocentric Kepler arc (V1, V3)."""
    taus = np.append(np.arange(0.0, sol.dt, step), sol.dt)
    states = [propagate_kepler(sol.r1, sol.v1, tau, MU_SUN) for tau in taus]
    return sol.t0 + taus, np.array([s[0] for s in states]), np.array([s[1] for s in states])


def info(sol, extra: dict[str, str] | None = None) -> dict[str, str]:
    num = lambda x, d=3: f"{x:.{d}f}".replace(".", ",")  # noqa: E731
    return {
        "Старт": fmt_date(sol.t0),
        "Прибуття": fmt_date(sol.t_arr),
        "Тривалість": f"{num(sol.dt / DAY, 1)} діб",
        "Δv старту": f"{num(sol.dv_dep)} км/с",
        "Δv гальмування": f"{num(sol.dv_arr)} км/с",
        "Δv сумарне": f"{num(sol.dv_total)} км/с",
        **(extra or {}),
    }


def phase_text(eph, sol) -> str:
    return f"{np.degrees(phase_angle(eph, sol.t0)):.1f}°".replace(".", ",")


def angle_text(sol) -> str:
    theta = np.degrees(transfer_angle(sol.r1, sol.r2))
    text = f"{theta:.1f}°".replace(".", ",")
    if sol.model == "V3":
        text += f" (тип {'I' if theta < 180 else 'II'})"
    return text


def arc_entry(id, label, model, eph_key, eph, sol, epoch0, color):
    t, r, v = kepler_arc(sol)
    events = [(sol.t0, "Старт"), (sol.t_arr, "Прибуття")]
    extra = info(sol, {"Фазовий кут φ₀": phase_text(eph, sol), "Кутова дальність": angle_text(sol)})
    v_inf = (sol.v_inf_dep, sol.v_inf_arr)
    return ve.trajectory_entry(
        id, model, label, eph_key, epoch0, t, r, v, events, extra, color, v_inf=v_inf
    )


def v1_miss_entry(sol, eph, epoch0):
    """V1's launch date and v_inf (along Earth's velocity) among the planets on real orbits.

    Sun's gravity only, like the other patched-conic arcs; the spacecraft misses Mars.
    """
    r1, v_earth = eph.state("earth", sol.t0)
    v_inf = np.linalg.norm(sol.v_inf_dep) * v_earth / np.linalg.norm(v_earth)
    taus = np.arange(0.0, MISS_DAYS * DAY + 1.0, PATH_STEP)
    states = [propagate_kepler(r1, v_earth + v_inf, tau, MU_SUN) for tau in taus]
    r = np.array([s[0] for s in states])
    v = np.array([s[1] for s in states])
    t = sol.t0 + taus
    miss = np.linalg.norm(r - eph.state("mars", t)[0], axis=1)
    planned = propagate_kepler(r1, v_earth + v_inf, sol.dt, MU_SUN)[0]
    at_arrival = np.linalg.norm(planned - eph.state("mars", sol.t_arr)[0])
    closest = int(np.argmin(miss))

    num = lambda x, d=1: f"{x:.{d}f}".replace(".", ",")  # noqa: E731
    text = {
        "Тривалість за V1": f"{num(sol.dt / DAY)} діб",
        "Δv старту": f"{num(sol.dv_dep, 3)} км/с",
        "Фазовий кут φ₀": phase_text(eph, sol),
        "Промах": f"{num(at_arrival / 1e6)} млн км",
        "Найближче до Марса": f"{num(miss[closest] / 1e6)} млн км",
        "Доба зближення": f"{taus[closest] / DAY:.0f}",
    }
    events = [
        (sol.t0, "Старт"),
        (sol.t_arr, "Прибуття за V1"),
        (t[closest], "Найближче до Марса"),
    ]
    return ve.trajectory_entry(
        "v1-miss",
        "V1",
        "V1 на реальних орбітах",
        "standish",
        epoch0,
        t,
        r,
        v,
        events,
        text,
        MISS_COLOR,
        v_inf=(v_inf, np.zeros(3)),
        planned_arrival=sol.t_arr,
    )


def build(out: Path = DEFAULT_OUT) -> Path:
    epoch0 = t_from_datetime(EPOCH0)
    times = np.arange(epoch0, t_from_datetime(T_END) + 0.5 * TRACK_STEP, TRACK_STEP)

    v1, v3 = V1AnalyticModel(), V3PatchedModel()
    ephemerides = {
        key: {
            "label": label,
            "bodies": [ve.body_entry(eph, b, epoch0, times) for b in ("earth", "mars")],
        }
        for key, label, eph in (
            ("circular", "колові компланарні орбіти (V1)", v1.eph),
            ("standish", "орбіти Standish (V3)", v3.eph),
        )
    }
    context = []
    if DEFAULT_KERNEL.exists():
        with DE440Ephemeris() as de:
            context = [ve.body_entry(de, b, epoch0, times) for b in CONTEXT]

    trajectories = [
        arc_entry(
            "v1-baseline",
            "V1: Гоман, колові орбіти",
            "V1",
            "circular",
            v1.eph,
            v1.baseline(),
            epoch0,
            COLORS["v1"],
        ),
        v1_miss_entry(v1.baseline(), v3.eph, epoch0),
        arc_entry(
            "v3-baseline",
            "V3: оптимум 2026 (тип II)",
            "V3",
            "standish",
            v3.eph,
            v3.baseline(),
            epoch0,
            COLORS["v3"],
        ),
        arc_entry(
            "v3-type1",
            "V3: тип I (межа 180°)",
            "V3",
            "standish",
            v3.eph,
            v3.optimum(transfer_type="I"),
            epoch0,
            COLORS["type1"],
        ),
        arc_entry(
            "v3-fast",
            "V3: швидкий, 180 діб",
            "V3",
            "standish",
            v3.eph,
            v3.best_for_flight_time(180 * DAY),
            epoch0,
            COLORS["fast"],
        ),
    ]
    scene = ve.build_scene(EPOCH0, T_END, ephemerides, trajectories, context)
    return ve.write_scene(scene, out)


def main(out: Path | None = None, quick: bool = False) -> dict[str, Path]:
    """Write the scene (quick: kept for run_all, no effect); return its path."""
    path = build(DEFAULT_OUT if out is None else Path(out) / "scene.json")
    print(f"-> {path} ({path.stat().st_size / 1e6:.2f} МБ)")
    return {"scene": path}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, help="write scene.json to this directory")
    parser.add_argument("--quick", action="store_true", help="kept for run_all; no effect")
    args = parser.parse_args()
    main(out=args.out, quick=args.quick)
