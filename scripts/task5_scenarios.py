"""Task 5: the baseline compared with alternative scenarios.

Reference: the V3 minimum-dv transfer of the 2026 window to a circular 400 km
orbit at Mars. Alternatives (MODEL-V1 §8, MODEL-V2 §8, MODEL-V3 §8):
    idealised Hohmann (V1) and the same with the pull of Earth and Mars (V2);
    the best type I transfer and a fast 180-day transfer (V3), a fast tangent
    launch of the same duration (V1);
    a bi-elliptic transfer through 2 AU (V1);
    another target orbit: ellipse 300 x 45 000 km; a flyby without braking;
    other launch windows: 2028-29 and 2031 (V3).

Outputs (default locations, or all in --out):
    docs/images/task5_scenarios_dv.pdf          dv of each scenario (departure + arrival)
    docs/images/task5_scenarios_orbits.pdf      heliocentric paths of the main alternatives
    docs/tables/task5_scenarios.tex             comparison table
    results/task5_scenarios.txt                 the same as text + flyby turn angle

Usage:
    uv run python scripts/task5_scenarios.py [--quick] [--out DIR]
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from marsflight import plotting, results
from marsflight.conics import arrival_dv, departure_dv, eccentricity_from_radii
from marsflight.constants import AU, DAY, MU_EARTH, MU_MARS, R_MARS
from marsflight.models.v1_analytic import V1AnalyticModel
from marsflight.models.v2_planar import V2PlanarModel
from marsflight.models.v3_patched import V3PatchedModel
from marsflight.results import fmt, fmt_date
from marsflight.timeutil import datetime_from_t

FAST_DT = 180 * DAY
R_BIELLIPTIC = 2.0 * AU
TARGET_ELLIPSE = (300.0, 45_000.0)  # periapsis and apoapsis altitudes at Mars, km
# Window around the V1 Hohmann date, as for 2026 (01.08.2026-01.02.2027 around 15.11.2026)
WINDOW_BEFORE, WINDOW_AFTER = 106 * DAY, 78 * DAY


@dataclass
class Scenario:
    key: str
    label: str
    model: str
    t0: float | None
    dt: float
    dv_dep: float
    dv_arr: float
    v_inf_arr: float
    dv_mid: float = 0.0  # deep-space burn (bi-elliptic)
    note: str = ""

    @property
    def dv_total(self) -> float:
        return self.dv_dep + self.dv_mid + self.dv_arr


def from_solution(key, label, sol, dv_arr=None, note="") -> Scenario:
    return Scenario(
        key,
        label,
        sol.model,
        sol.t0,
        sol.dt,
        sol.dv_dep,
        sol.dv_arr if dv_arr is None else dv_arr,
        float(np.linalg.norm(sol.v_inf_arr)),
        note=note,
    )


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------


def tangent_for_dt(v1: V1AnalyticModel, dt: float):
    """Tangent-launch transfer with the given time of flight (V1 §4.2)."""
    e = brentq(lambda e: v1.tangent_transfer(e).dt - dt, v1.hohmann.e * (1 + 1e-9), 0.95)
    return v1.tangent_transfer(e)


def bielliptic(v1: V1AnalyticModel, r_b: float) -> dict:
    """Earth -> r_b -> Mars on two half-ellipses, circular coplanar orbits (V1 §8 (г))."""
    mu, r1, r2 = v1.mu, v1.r_e, v1.r_m
    a1, a2 = (r1 + r_b) / 2, (r2 + r_b) / 2
    v_p1 = np.sqrt(mu * (2 / r1 - 1 / a1))
    v_a1 = np.sqrt(mu * (2 / r_b - 1 / a1))
    v_a2 = np.sqrt(mu * (2 / r_b - 1 / a2))
    v_p2 = np.sqrt(mu * (2 / r2 - 1 / a2))  # r2 < r_b: Mars is at the periapsis of leg 2
    v_inf_dep, v_inf_arr = v_p1 - v1.v_e, v_p2 - v1.v_m
    return {
        "dt": np.pi * (np.sqrt(a1**3 / mu) + np.sqrt(a2**3 / mu)),
        "v_inf_dep": v_inf_dep,
        "v_inf_arr": v_inf_arr,
        "dv_mid": v_a2 - v_a1,
        "helio_sum": v_inf_dep + (v_a2 - v_a1) + v_inf_arr,
        "a": (a1, a2),
    }


def window_model(t_hohmann: float) -> V3PatchedModel:
    return V3PatchedModel(window=(t_hohmann - WINDOW_BEFORE, t_hohmann + WINDOW_AFTER))


def flyby_turn(v_inf: float, r_p: float) -> float:
    """Turn angle of the Mars flyby hyperbola, rad (V3 §5.3)."""
    e = 1 + r_p * v_inf**2 / MU_MARS
    return 2 * np.arcsin(1 / e)


def scenarios(v1, v2, v3) -> tuple[list[Scenario], dict]:
    base = v3.baseline()
    out = [from_solution("base", "Базовий: оптимум 2026, тип II", base)]
    out.append(from_solution("hohmann", "Гоман (колові орбіти)", v1.baseline()))
    out.append(from_solution("v2", "Гоман з тяжінням Землі й Марса", v2.baseline().solution))

    type1 = v3.optimum(transfer_type="I")
    out.append(from_solution("type1", "Найкращий тип I (межа 180°)", type1))
    fast = v3.best_for_flight_time(FAST_DT)
    out.append(from_solution("fast", "Швидкий, $\\Delta t$ = 180 діб", fast))

    tan = tangent_for_dt(v1, FAST_DT)
    t_tan = v1.time_of_phase(tan.phi0, v1.baseline().t0 - 0.5 * v1.synodic_period())
    out.append(
        Scenario(
            "tangent",
            "Швидкий, дотичний старт",
            "V1",
            t_tan,
            tan.dt,
            tan.dv_dep,
            tan.dv_arr,
            tan.v_inf_arr,
        )
    )

    bi = bielliptic(v1, R_BIELLIPTIC)
    out.append(
        Scenario(
            "bielliptic",
            "Біеліптичний через 2 а.о.",
            "V1",
            None,
            bi["dt"],
            float(departure_dv(bi["v_inf_dep"], v1.r_park, MU_EARTH)),
            float(arrival_dv(bi["v_inf_arr"], v1.r_target, MU_MARS)),
            bi["v_inf_arr"],
            dv_mid=bi["dv_mid"],
        )
    )

    rp, ra = (R_MARS + h for h in TARGET_ELLIPSE)
    ell = V3PatchedModel(r_target=rp, e_target=eccentricity_from_radii(rp, ra)).baseline()
    out.append(from_solution("ellipse", r"Еліптична орбіта 300 $\times$ 45 000 км", ell))

    flyby = v3.optimum(key="dv_dep")
    out.append(from_solution("flyby", "Проліт Марса без гальмування", flyby, dv_arr=0.0))

    windows = v1.hohmann_windows(n=3)
    for key, t_h in (("w2028", windows[1]), ("w2030", windows[2])):
        sol = window_model(t_h).baseline()
        out.append(from_solution(key, f"Вікно {datetime_from_t(sol.t0).year} р.", sol))

    extra = {
        "bielliptic": bi,
        "turn": flyby_turn(float(np.linalg.norm(flyby.v_inf_arr)), v3.r_target),
        "solutions": {"base": base, "type1": type1, "fast": fast},
    }
    return out, extra


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def days(dt: float) -> str:
    """'311 діб', '272 доби', '1 доба': Ukrainian agreement with the rounded number of days."""
    n = round(dt / DAY)
    if n % 10 == 1 and n % 100 != 11:
        word = "доба"
    elif n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        word = "доби"
    else:
        word = "діб"
    return f"{n} {word}"


def plot_dv(rows, out):
    fig, ax = plt.subplots(figsize=(plotting.TEXT_WIDTH, 4.4))
    y = np.arange(len(rows))[::-1]
    dep = np.array([r.dv_dep for r in rows])
    mid = np.array([r.dv_mid for r in rows])
    arr = np.array([r.dv_arr for r in rows])
    kw = {"height": 0.62, "edgecolor": "white", "linewidth": 1.0}
    ax.barh(y, dep, color=plotting.COLORS["earth"], label=r"$\Delta v_{dep}$ (Земля)", **kw)
    ax.barh(y, mid, left=dep, color=plotting.ORBIT, label="проміжний імпульс", **kw)
    ax.barh(
        y,
        arr,
        left=dep + mid,
        color=plotting.COLORS["mars"],
        label=r"$\Delta v_{arr}$ (Марс)",
        **kw,
    )
    for yi, r in zip(y, rows, strict=True):
        ax.annotate(
            f"{plotting.comma(r.dv_total, 2)} км/с, {days(r.dt)}",
            (r.dv_total, yi),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=7,
            color=plotting.INK,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0},
        )
    base = rows[0].dv_total
    ax.axvline(base, color=plotting.INK_SECONDARY, lw=0.6, ls=":")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r.label} ({r.model})" for r in rows], fontsize=7)
    ax.set_xlim(0, 1.3 * max(r.dv_total for r in rows))
    ax.set_xlabel("Затрати характеристичної швидкості, км/с")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=7)
    return plotting.save(fig, "task5_scenarios_dv", out)


def plot_orbits(v1, v3, extra, out):
    fig, ax = plt.subplots(figsize=plotting.SQUARE)
    a = np.linspace(0, 2 * np.pi, 361)
    for body in ("earth", "mars"):
        xy = plotting._orbit_points(v3.eph, body, extra["solutions"]["base"].t0)
        ax.plot(xy[:, 0], xy[:, 1], color=plotting.ORBIT, lw=0.8, zorder=1)
    ax.plot(0, 0, "o", ms=8, color=plotting.COLORS["sun"], mec=plotting.INK_SECONDARY, mew=0.5)

    sols = extra["solutions"]
    styles = {
        "base": (plotting.INK, "-", f"базовий (тип II, {days(sols['base'].dt)})"),
        "type1": (plotting.COLORS["earth"], "-", f"тип I ({days(sols['type1'].dt)})"),
        "fast": (plotting.COLORS["mars"], "-", f"швидкий ({days(sols['fast'].dt)})"),
    }
    for key, (color, ls, label) in styles.items():
        sol = sols[key]
        path = v3.trajectory(sol, 300) / AU
        ax.plot(path[:, 0], path[:, 1], color=color, ls=ls, lw=1.6, label=label, zorder=3)
        ax.plot(*path[-1, :2], "o", ms=5, color=color, mec="white", mew=0.8, zorder=4)

    # bi-elliptic legs in V1's frame, rotated so that it starts at the baseline departure point
    bi = extra["bielliptic"]
    lam0 = np.arctan2(*extra["solutions"]["base"].r1[1::-1])
    r1, r2, rb = v1.r_e, v1.r_m, R_BIELLIPTIC
    nu = np.linspace(0, np.pi, 200)
    e1 = (rb - r1) / (rb + r1)
    leg1 = bi["a"][0] * (1 - e1**2) / (1 + e1 * np.cos(nu))
    e2 = (rb - r2) / (rb + r2)
    leg2 = bi["a"][1] * (1 - e2**2) / (1 - e2 * np.cos(nu))  # from r_b (apoapsis) to r_2
    ang = np.concatenate([lam0 + nu, lam0 + np.pi + nu])
    rad = np.concatenate([leg1, leg2]) / AU
    ax.plot(
        rad * np.cos(ang),
        rad * np.sin(ang),
        color=plotting.INK_SECONDARY,
        ls="--",
        lw=1.0,
        label="біеліптичний (V1)",
    )
    ax.plot(rb / AU * np.cos(a), rb / AU * np.sin(a), color=plotting.GRID, lw=0.6, zorder=0)

    ax.set_aspect("equal")
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-2.2, 2.2)
    ax.set_xlabel("$x$, а.о.")
    ax.set_ylabel("$y$, а.о.")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=7)
    return plotting.save(fig, "task5_scenarios_orbits", out)


# ---------------------------------------------------------------------------
# Table and log
# ---------------------------------------------------------------------------


def _signed(x: float) -> str:
    return ("$-$" if x < 0 else "+") + fmt(abs(x), 3)


def _date(t):
    return "---" if t is None else fmt_date(t)


def table(rows, out):
    header = [
        "Сценарій",
        "Модель",
        "Старт",
        r"$\Delta t$, доби",
        r"$\Delta v_{dep}$",
        r"$\Delta v_{arr}$",
        r"$\Delta v_\Sigma$",
        r"$\delta(\Delta v_\Sigma)$",
    ]
    base = rows[0].dv_total
    body = []
    for r in rows:
        arr = fmt(r.dv_arr, 3)
        if r.dv_mid:
            arr = f"{arr} (+{fmt(r.dv_mid, 3)})"
        body.append(
            [
                r.label,
                r.model,
                _date(r.t0),
                fmt(r.dt / DAY, 0),
                fmt(r.dv_dep, 3),
                arr,
                fmt(r.dv_total, 3),
                "---" if r.key == "base" else _signed(r.dv_total - base),
            ]
        )
    return results.to_latex_table(
        body,
        header,
        r"Порівняння базового перельоту з альтернативними сценаріями ($\Delta v$ у км/с; "
        r"для біеліптичного в дужках проміжний імпульс)",
        "tab:task5-scenarios",
        "task5_scenarios",
        out,
        align="llcccccc",
    )


def num(x, digits=3):
    return fmt(x, digits, latex=False)


def log_text(rows, extra) -> str:
    base = rows[0].dv_total
    lines = [
        "Пункт 5. Порівняння з альтернативними сценаріями",
        "",
        "  сценарій                               модель  старт        dt, діб  dv_dep  dv_arr  "
        "dv_sum  різниця, м/с  v_inf_a",
    ]
    for r in rows:
        label = r.label.replace("$\\Delta t$", "dt").replace("$\\times$", "x")
        lines.append(
            f"  {label:38s} {r.model:6s}  {_date(r.t0) if r.t0 else '-':10s}  "
            f"{num(r.dt / DAY, 0):>7s}  {num(r.dv_dep):>6s}  {num(r.dv_arr + r.dv_mid):>6s}  "
            f"{num(r.dv_total):>6s}  {num((r.dv_total - base) * 1e3, 0):>12s}  "
            f"{num(r.v_inf_arr, 2):>7s}"
        )
    bi = extra["bielliptic"]
    lines += [
        "",
        f"Біеліптичний: геліоцентрична сума {num(bi['helio_sum'], 2)} км/с "
        f"(v_inf,d {num(bi['v_inf_dep'], 2)} + проміжний {num(bi['dv_mid'], 2)} + "
        f"v_inf,a {num(bi['v_inf_arr'], 2)}), тривалість {num(bi['dt'] / DAY, 0)} діб",
        f"Проліт без гальмування: кут повороту вектора швидкості при перицентрі 400 км "
        f"{num(np.degrees(extra['turn']), 1)} град",
    ]
    return "\n".join(lines)


def main(quick: bool = False, out: Path | None = None, refresh: bool = False) -> dict[str, Path]:
    """Compute and write all outputs; return their paths (quick and refresh: no heavy parts)."""
    plotting.setup_style()
    v1, v2, v3 = V1AnalyticModel(), V2PlanarModel(), V3PatchedModel()
    rows, extra = scenarios(v1, v2, v3)
    text = log_text(rows, extra)
    paths = {
        "dv": plot_dv(rows, out),
        "orbits": plot_orbits(v1, v3, extra, out),
        "table": table(rows, out),
        "log": results.write_text("task5_scenarios", text, out),
    }
    print(text)
    print()
    for path in paths.values():
        print(f"-> {path}")
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="kept for run_all; no effect")
    parser.add_argument("--out", type=Path, help="write all outputs to this directory")
    args = parser.parse_args()
    main(quick=args.quick, out=args.out)
