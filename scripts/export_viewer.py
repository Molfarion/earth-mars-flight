"""Export the scene for the 3-D viewer (viewer/data/scene.json).

Trajectories:
    V1  Hohmann transfer on circular orbits (drawn with V1's circular Earth and Mars);
    V2  the same, integrated numerically and targeted (from Earth's SOI exit);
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
from marsflight.models.v1_analytic import V1AnalyticModel
from marsflight.models.v2_planar import V2PlanarModel
from marsflight.models.v3_patched import V3PatchedModel
from marsflight.results import fmt_date
from marsflight.timeutil import t_from_datetime

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "viewer" / "data" / "scene.json"
EPOCH0 = datetime(2026, 8, 1)
T_END = datetime(2027, 10, 15)
TRACK_STEP = 1.0 * DAY
PATH_STEP = 0.5 * DAY
CONTEXT = ("mercury", "venus", "jupiter")
COLORS = {"v1": "#bdbdbd", "v2": "#ffffff", "v3": "#ffd54a", "type1": "#7fc4ff", "fast": "#ff8a65"}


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


def arc_entry(id, label, model, eph_key, sol, epoch0, color):
    t, r, v = kepler_arc(sol)
    events = [(sol.t0, "Старт з опорної орбіти"), (sol.t_arr, "Прибуття до Марса")]
    return ve.trajectory_entry(id, model, label, eph_key, epoch0, t, r, v, events, info(sol), color)


def v2_entry(result, epoch0):
    traj = result.trajectory
    t = np.append(np.arange(result.t_soi_earth, traj.t_end, PATH_STEP), traj.t_end)
    sol = result.solution
    events = [
        (result.t_soi_earth, "Вихід зі сфери дії Землі"),
        (result.t_soi_mars, "Вхід у сферу дії Марса"),
        (traj.t_end, "Перицентр біля Марса"),
    ]
    extra = {"Прицільна дальність": f"{result.b:.0f} км".replace(".", ",")}
    return ve.trajectory_entry(
        "v2-baseline",
        "V2",
        "V2: чисельна, з тяжінням Землі й Марса",
        "circular",
        epoch0,
        t,
        traj.r(t),
        traj.v(t),
        events,
        info(sol, extra),
        COLORS["v2"],
    )


def build(out: Path = DEFAULT_OUT) -> Path:
    epoch0 = t_from_datetime(EPOCH0)
    times = np.arange(epoch0, t_from_datetime(T_END) + 0.5 * TRACK_STEP, TRACK_STEP)

    v1, v2, v3 = V1AnalyticModel(), V2PlanarModel(), V3PatchedModel()
    ephemerides = {
        key: {
            "label": label,
            "bodies": [ve.body_entry(eph, b, epoch0, times) for b in ("earth", "mars")],
        }
        for key, label, eph in (
            ("circular", "колові компланарні орбіти (V1, V2)", v1.eph),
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
            v1.baseline(),
            epoch0,
            COLORS["v1"],
        ),
        v2_entry(v2.baseline(), epoch0),
        arc_entry(
            "v3-baseline",
            "V3: оптимум 2026 (тип II)",
            "V3",
            "standish",
            v3.baseline(),
            epoch0,
            COLORS["v3"],
        ),
        arc_entry(
            "v3-type1",
            "V3: найкращий тип I",
            "V3",
            "standish",
            v3.optimum(transfer_type="I"),
            epoch0,
            COLORS["type1"],
        ),
        arc_entry(
            "v3-fast",
            "V3: швидкий, 180 діб",
            "V3",
            "standish",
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
