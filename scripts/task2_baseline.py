"""Task 2: the baseline Earth -> Mars trajectory.

Models:
    V1  circular coplanar orbits, Hohmann transfer in the 2026 window;
    V2  the same geometry integrated numerically (Sun + Earth + Mars), targeted
        from the parking orbit to the Mars periapsis at V1's dates;
    V3  Standish orbits, 3-D Lambert, minimum-dv transfer of the 2026 window.
The V4 column is added in stage 7.

Outputs (default locations, or all in --out):
    docs/images/v1_baseline_trajectory.pdf   V1 transfer in the ecliptic plane
    docs/images/v1_porkchop.pdf              V1: total dv over (phase angle, time of flight)
    docs/images/v3_baseline_trajectory.pdf   V3 transfer, projected on the ecliptic
    docs/images/v3_porkchop.pdf              V3: total dv over (departure date, time of flight)
    docs/tables/task2_baseline.tex           parameters of the baseline trajectory, V1-V3
    results/task2_baseline.txt               the same as text + run settings

Usage:
    uv run python scripts/task2_baseline.py [--quick] [--out DIR] [--refresh]
"""

import argparse
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from marsflight import plotting, results
from marsflight.constants import AU, DAY, DEG, MU_SUN, R_EARTH, R_MARS
from marsflight.kepler import state_to_elements
from marsflight.lambert import transfer_angle
from marsflight.models.v1_analytic import V1AnalyticModel
from marsflight.models.v2_planar import V2PlanarModel
from marsflight.models.v3_patched import DT_RANGE as V3_DT_RANGE
from marsflight.models.v3_patched import WINDOW_2026, V3PatchedModel
from marsflight.results import fmt
from marsflight.timeutil import datetime_from_t

# Porkchop grid of V1 (MODEL-V1-ANALYTIC.md §6.1): phase angle, deg x time of flight, days
PHI0_RANGE = (-60.0, 120.0)
DT_RANGE = (80.0, 450.0)
GRID_N = {"quick": 31, "full": 121}
V3_GRID_N = {"quick": 25, "full": 121}
DV_LEVELS = np.arange(5.5, 15.01, 0.5)  # km/s; above 15 km/s shares the darkest colour
DV_LINES = [6, 7, 8, 10, 12, 14]


def porkchop_grid(model: V1AnalyticModel, n: int, cache_dir: Path | None, refresh: bool):
    """Total dv etc. on an n x n grid, cached in results/cache."""
    phi0 = np.linspace(*PHI0_RANGE, n)
    dt = np.linspace(*DT_RANGE, n)
    params = {
        "model": model.name,
        "phi0": [*PHI0_RANGE, n],
        "dt": [*DT_RANGE, n],
        "r_park": model.r_park,
        "r_target": model.r_target,
        "e_target": model.e_target,
    }
    return results.cached(
        "v1_porkchop",
        lambda: model.grid(phi0 * DEG, dt * DAY),
        params,
        out_dir=cache_dir,
        refresh=refresh,
    )


def v3_grid(model: V3PatchedModel, n: int, cache_dir: Path | None, refresh: bool):
    """V3 porkchop over (departure date, time of flight), cached."""
    t0, dt = model.default_axes(n, n)
    params = {
        "model": model.name,
        "eph": type(model.eph).__name__,
        "t0": [*model.window, n],
        "dt": [*model.dt_range, n],
        "r_park": model.r_park,
        "r_target": model.r_target,
        "e_target": model.e_target,
    }
    return results.cached(
        "v3_porkchop", lambda: model.grid(t0, dt), params, out_dir=cache_dir, refresh=refresh
    )


def plot_trajectory(model, sol, name, out):
    fig, ax = plt.subplots(figsize=plotting.SQUARE)
    plotting.plot_transfer_2d(ax, model, sol)
    return plotting.save(fig, name, out)


def plot_porkchop(model, grid, out):
    phi0 = grid["phi0"] / DEG
    dt = grid["dt"] / DAY
    fig, ax = plt.subplots(figsize=plotting.FULL)
    plotting.plot_porkchop(
        ax,
        phi0,
        dt,
        grid["dv_total"],
        DV_LEVELS,
        r"$\Delta v_\Sigma$, км/с",
        line_levels=DV_LINES,
        mark_min=False,
    )
    # the exact Hohmann point rather than the nearest grid node
    h_phi, h_dt = model.hohmann_phase() / DEG, model.hohmann.tof / DAY
    ax.plot(h_phi, h_dt, "o", ms=7, mfc=plotting.INK, mec="white", mew=1.0, zorder=5)
    ax.annotate(
        f"Гоман, {plotting.comma(model.baseline().dv_total, 2)} км/с",
        (h_phi, h_dt),
        xytext=(8, 6),
        textcoords="offset points",
        color=plotting.INK,
    )
    ax.set_xlabel(r"Фазовий кут при старті $\varphi_0$, °")
    ax.set_ylabel(r"Тривалість перельоту $\Delta t$, доби")
    return plotting.save(fig, "v1_porkchop", out)


def date_axis(ax) -> None:
    """Departure dates on the x axis: ticks on the 1st of each month, dd.mm.yy."""
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m.%y"))


def plot_v3_porkchop(model, grid, best, out):
    x = mdates.date2num([datetime_from_t(t) for t in grid["t0"]])
    dt = grid["dt"] / DAY
    fig, ax = plt.subplots(figsize=plotting.FULL)
    plotting.plot_porkchop(
        ax,
        x,
        dt,
        grid["dv_total"],
        DV_LEVELS,
        r"$\Delta v_\Sigma$, км/с",
        line_levels=DV_LINES,
        mark_min=False,
    )
    # the 180 deg ridge between type I (below) and type II (above)
    ridge = ax.contour(
        x, dt, grid["dtheta"], levels=[np.pi], colors=plotting.INK, linewidths=0.8, linestyles="--"
    )
    ax.clabel(ridge, fmt=lambda v: "180°", fontsize=7, colors=plotting.INK)
    bx = mdates.date2num(datetime_from_t(best.t0))
    ax.plot(bx, best.dt / DAY, "o", ms=7, mfc=plotting.INK, mec="white", mew=1.0, zorder=5)
    ax.annotate(
        f"min {plotting.comma(best.dv_total, 2)} км/с",
        (bx, best.dt / DAY),
        xytext=(8, 6),
        textcoords="offset points",
        color=plotting.INK,
    )
    date_axis(ax)
    ax.set_xlabel("Дата старту")
    ax.set_ylabel(r"Тривалість перельоту $\Delta t$, доби")
    return plotting.save(fig, "v3_porkchop", out)


def transfer_orbit(sol):
    """Heliocentric elements of a Lambert arc (a [AU], e, i [deg])."""
    el = state_to_elements(sol.r1, sol.v1, MU_SUN)
    return el.a / AU, el.e, el.i / DEG


def extra_rows(v1, sol1, v3, sol3):
    """Rows beyond SOLUTION_QUANTITIES; columns V1, V2, V3 (LaTeX). V2's arc has no
    single heliocentric conic, hence the dashes."""
    h = v1.hohmann
    a3, e3, i3 = transfer_orbit(sol3)
    phase1 = fmt(v1.phase(sol1.t0) / DEG, 1)
    dash = "---"
    return [
        [r"Фазовий кут $\varphi_0$", r"$^\circ$", phase1, phase1, fmt(v3.phase(sol3.t0) / DEG, 1)],
        [
            r"Кутова дальність $\Delta\theta$",
            r"$^\circ$",
            fmt(180.0, 1),
            dash,
            fmt(transfer_angle(sol3.r1, sol3.r2) / DEG, 1),
        ],
        [r"Велика піввісь $a$", "а.о.", fmt(h.a / AU, 4), dash, fmt(a3, 4)],
        [r"Ексцентриситет $e$", "", fmt(h.e, 4), dash, fmt(e3, 4)],
        [r"Нахил $i$", r"$^\circ$", fmt(0.0, 2), fmt(0.0, 2), fmt(i3, 2)],
    ]


def num(x, digits):
    return fmt(x, digits, latex=False)


def log_text(model, sol, grid, n, v2_result, v3, sol3, grid3, n3) -> str:
    """Plain-text log (cp1251-safe: no Greek letters, it is also printed)."""
    h = model.hohmann
    i, j = np.unravel_index(np.nanargmin(grid["dv_total"]), grid["dv_total"].shape)

    extra = [
        ("Фазовий кут phi0", f"{num(model.phase(sol.t0) / DEG, 2)} град"),
        ("Велика піввісь a", f"{num(h.a / AU, 4)} а.о."),
        ("Ексцентриситет e", num(h.e, 4)),
        ("Синодичний період", f"{num(model.synodic_period() / DAY, 1)} діб"),
    ]
    lines = [
        "Пункт 2. Базова траєкторія",
        "",
        "Налаштування",
        f"  опорна орбіта Землі : h = {num(model.r_park - R_EARTH, 0)} км, кругова",
        f"  цільова орбіта Марса: h = {num(model.r_target - R_MARS, 0)} км, "
        f"e = {num(model.e_target, 2)}",
        f"  сітка porkchop      : {n} x {n}; phi0 від {num(PHI0_RANGE[0], 0)} до "
        f"{num(PHI0_RANGE[1], 0)} град; dt від {num(DT_RANGE[0], 0)} до {num(DT_RANGE[1], 0)} діб",
        "",
        results.solution_text(sol, extra=extra),
        "",
        "Мінімум на сітці (перевірка: має збігатися з Гоманом з точністю до кроку)",
        f"  phi0 = {fmt(grid['phi0'][j] / DEG, 1, latex=False)} град, "
        f"dt = {fmt(grid['dt'][i] / DAY, 1, latex=False)} діб, "
        f"dv = {fmt(grid['dv_total'][i, j], 3, latex=False)} км/с",
        "",
        *v2_lines(sol, v2_result),
        "",
        *v3_lines(v3, sol3, grid3, n3),
    ]
    return "\n".join(lines)


def v2_lines(sol1, res) -> list[str]:
    sol2 = res.solution
    err = V2PlanarModel.patched_conics_error(sol1, sol2)
    extra = [
        ("Перицентр біля Марса", f"{num(res.r_p - R_MARS, 1)} км (висота)"),
        ("Прицільна дальність b", f"{num(res.b, 0)} км"),
        ("Ітерації прицілювання", " + ".join(str(st.iterations) for st in res.stages)),
    ]
    return [
        results.solution_text(sol2, extra=extra),
        "",
        "Похибка склеєних конік, V2 - V1",
        f"  dv відльоту   : {num(err['dv_dep'] * 1e3, 1)} м/с",
        f"  dv гальмування: {num(err['dv_arr'] * 1e3, 1)} м/с",
        f"  dv сумарне    : {num(err['dv_total'] * 1e3, 1)} м/с",
    ]


def v3_lines(v3, sol3, grid3, n3) -> list[str]:
    a3, e3, i3 = transfer_orbit(sol3)
    kind = "II" if transfer_angle(sol3.r1, sol3.r2) > np.pi else "I"
    extra = [
        ("Фазовий кут phi0", f"{num(v3.phase(sol3.t0) / DEG, 2)} град"),
        ("Кутова дальність", f"{num(transfer_angle(sol3.r1, sol3.r2) / DEG, 2)} град (тип {kind})"),
        ("Орбіта перельоту", f"a = {num(a3, 4)} а.о., e = {num(e3, 4)}, i = {num(i3, 2)} град"),
    ]
    best_type_i = v3.optimum(grid3, transfer_type="I")
    t_lo, t_hi = WINDOW_2026
    return [
        results.solution_text(sol3, extra=extra),
        "",
        f"  сітка porkchop: {n3} x {n3}; "
        f"старт {results.fmt_date(t_lo)} - {results.fmt_date(t_hi)}; "
        f"dt від {num(V3_DT_RANGE[0] / DAY, 0)} до {num(V3_DT_RANGE[1] / DAY, 0)} діб",
        f"  найкращий переліт типу I: {results.fmt_date(best_type_i.t0)}, "
        f"{num(best_type_i.dt / DAY, 1)} діб, dv = {num(best_type_i.dv_total, 3)} км/с",
    ]


def main(quick: bool = False, out: Path | None = None, refresh: bool = False) -> dict[str, Path]:
    """Compute and write all outputs; return their paths."""
    plotting.setup_style()
    mode = "quick" if quick else "full"
    cache_dir = None if out is None else Path(out) / "cache"

    model = V1AnalyticModel()
    sol = model.baseline()
    n = GRID_N[mode]
    grid = porkchop_grid(model, n, cache_dir, refresh)

    v2_result = V2PlanarModel().baseline()

    v3 = V3PatchedModel()
    n3 = V3_GRID_N[mode]
    grid3 = v3_grid(v3, n3, cache_dir, refresh)
    sol3 = v3.optimum(grid3)

    text = log_text(model, sol, grid, n, v2_result, v3, sol3, grid3, n3)
    paths = {
        "v1_trajectory": plot_trajectory(model, sol, "v1_baseline_trajectory", out),
        "v1_porkchop": plot_porkchop(model, grid, out),
        "v3_trajectory": plot_trajectory(v3, sol3, "v3_baseline_trajectory", out),
        "v3_porkchop": plot_v3_porkchop(v3, grid3, sol3, out),
        "table": results.solution_table(
            [sol, v2_result.solution, sol3],
            "Параметри базової траєкторії",
            "tab:task2-baseline",
            "task2_baseline",
            out,
            extra_rows=extra_rows(model, sol, v3, sol3),
        ),
        "log": results.write_text("task2_baseline", text, out),
    }
    print(text)
    print()
    for path in paths.values():
        print(f"-> {path}")
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="coarse grid for a fast check")
    parser.add_argument("--out", type=Path, help="write all outputs to this directory")
    parser.add_argument("--refresh", action="store_true", help="recompute cached grids")
    args = parser.parse_args()
    main(quick=args.quick, out=args.out, refresh=args.refresh)
