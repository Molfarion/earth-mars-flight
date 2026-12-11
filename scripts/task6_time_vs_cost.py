"""Task 6: time of flight against cost (Pareto front).

dv*(dt) = min over the departure of the total dv for a fixed time of flight
(MODEL-V1 eq. 6.5, MODEL-V3 eq. 6.5):
    V1  min over the phase angle (circular orbits: valid for every window);
        for comparison, the tangent-launch family (V1 §4.2, departure at perihelion);
    V3  min over the departure date within the 2026 window (Standish orbits).
Flights shorter than the cheapest one form the Pareto front: they can only be
bought with more dv. Longer flights are dominated.

Outputs (default locations, or all in --out):
    docs/images/task6_time_vs_cost.pdf   dv*(dt) for V1, V3 and the tangent family;
                                         best departure date of V3 against dt
    docs/tables/task6_time_vs_cost.tex   dv* for selected flight times
    results/task6_time_vs_cost.txt       the same as text + cost of shorter flights

Usage:
    uv run python scripts/task6_time_vs_cost.py [--quick] [--out DIR] [--refresh]
"""

import argparse
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from marsflight import grids, plotting, results
from marsflight.constants import DAY, DEG
from marsflight.models.v1_analytic import V1AnalyticModel
from marsflight.models.v3_patched import V3PatchedModel
from marsflight.results import fmt, fmt_date
from marsflight.timeutil import datetime_from_t

V1_DT = (100.0, 450.0)  # days
V1_STEP = {"quick": 10.0, "full": 2.0}  # days
V3_GRID_N = {"quick": 25, "full": 121}
TANGENT_E = np.linspace(0.0, 0.6, 121)  # eccentricities above e_Hohmann are kept
TABLE_DT = (150.0, 180.0, 200.0, 230.0, 260.0, 300.0, 350.0, 400.0)  # days
SAVINGS = (30.0, 60.0, 90.0)  # days shorter than the cheapest flight


# ---------------------------------------------------------------------------
# Computations
# ---------------------------------------------------------------------------


def v1_front(model: V1AnalyticModel, step: float, cache_dir, refresh) -> dict:
    dt = np.arange(V1_DT[0], V1_DT[1] + 0.5 * step, step)
    params = {
        "model": model.name,
        "dt": [*V1_DT, step],
        "r_park": model.r_park,
        "r_target": model.r_target,
        "e_target": model.e_target,
    }
    return results.cached(
        "v1_pareto", lambda: model.pareto(dt * DAY), params, out_dir=cache_dir, refresh=refresh
    )


def v3_front(model: V3PatchedModel, grid, n: int, cache_dir, refresh) -> dict:
    params = {
        "model": model.name,
        "eph": type(model.eph).__name__,
        "t0": [*model.window, n],
        "dt": [*model.dt_range, n],
        "r_park": model.r_park,
        "r_target": model.r_target,
        "e_target": model.e_target,
    }
    front = results.cached(
        "v3_pareto", lambda: model.pareto(grid), params, out_dir=cache_dir, refresh=refresh
    )
    # the best date at the edge of the searched window: the true minimum may lie outside
    step = grid["t0"][1] - grid["t0"][0]
    front["at_edge"] = (front["t0"] < model.window[0] + step) | (
        front["t0"] > model.window[1] - step
    )
    return front


def tangent_family(model: V1AnalyticModel) -> dict:
    e_h = model.hohmann.e  # Hohmann itself: dt falls steeply just above it
    rows = [model.tangent_transfer(e) for e in (e_h, *TANGENT_E[TANGENT_E > e_h])]
    return {"dt": np.array([r.dt for r in rows]), "dv_total": np.array([r.dv_total for r in rows])}


def at(front, dt_days: float, key: str = "dv_total") -> float:
    """Value of a front at dt (linear interpolation; NaN outside)."""
    order = np.argsort(front["dt"])  # the tangent family comes with decreasing dt
    x = front["dt"][order] / DAY
    y = front[key][order]
    ok = np.isfinite(y)
    if not x[ok][0] <= dt_days <= x[ok][-1]:
        return np.nan
    return float(np.interp(dt_days, x[ok], y[ok]))


def cheapest(front) -> tuple[float, float]:
    k = int(np.nanargmin(front["dv_total"]))
    return float(front["dt"][k]), float(front["dv_total"][k])


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------


def plot_front(v1f, v3f, tangent, out):
    fig, (ax, ax_date) = plt.subplots(
        2, 1, figsize=(plotting.TEXT_WIDTH, 5.6), sharex=True, height_ratios=(2, 1)
    )
    blue = plotting.COLORS["earth"]
    for front, color, label in (
        (v1f, plotting.INK, "V1 (колові орбіти)"),
        (v3f, blue, "V3 (2026 р.)"),
    ):
        x, y = front["dt"] / DAY, front["dv_total"]
        k = int(np.nanargmin(y))
        ax.plot(x[: k + 1], y[: k + 1], color=color, lw=1.8, label=label)  # Pareto front
        ax.plot(x[k:], y[k:], color=color, lw=1.0, ls="--")  # dominated branch
        ax.plot(x[k], y[k], "o", ms=6, color=color, mec="white", mew=1.0, zorder=5)
    ax.plot(
        tangent["dt"] / DAY,
        tangent["dv_total"],
        color=plotting.COLORS["mars"],
        lw=1.4,
        label="V1, дотичний старт",
    )
    ax.set_ylim(5.5, 10.0)
    ax.set_ylabel(r"$\Delta v^*(\Delta t)$, км/с")
    ax.legend(loc="upper center", bbox_to_anchor=(0.55, 1.0))
    ax.annotate(
        "фронт Парето",
        (222, 7.5),
        color=plotting.INK,
        fontsize=8,
    )
    ax.annotate("доміновані розв'язки", (335, 5.58), color=plotting.INK_SECONDARY, fontsize=8)

    dates = [mdates.date2num(datetime_from_t(t)) if np.isfinite(t) else np.nan for t in v3f["t0"]]
    x = v3f["dt"] / DAY
    dates = np.array(dates)
    inside = ~v3f["at_edge"]
    ax_date.plot(x, np.where(inside, dates, np.nan), ".", ms=3, color=blue)
    ax_date.plot(x, np.where(inside, np.nan, dates), ".", ms=3, color=plotting.ORBIT)
    ax_date.yaxis.set_major_locator(mdates.MonthLocator())
    ax_date.yaxis.set_major_formatter(mdates.DateFormatter("%d.%m.%y"))
    ax_date.set_ylabel("Найкраща дата\nстарту (V3)")
    ax_date.set_xlabel(r"Тривалість перельоту $\Delta t$, доби")
    ax_date.set_xlim(V1_DT[0], V1_DT[1])
    fig.align_ylabels()
    return plotting.save(fig, "task6_time_vs_cost", out)


# ---------------------------------------------------------------------------
# Table and log
# ---------------------------------------------------------------------------


def _v3_date(v3f, dt_days):
    k = int(np.argmin(np.abs(v3f["dt"] / DAY - dt_days)))
    if abs(v3f["dt"][k] / DAY - dt_days) > 3 or not np.isfinite(v3f["t0"][k]):
        return None
    return float(v3f["t0"][k]), bool(v3f["at_edge"][k])


def table(v1f, v3f, tangent, out):
    header = [
        r"$\Delta t$, доби",
        r"$\Delta v^*$ (V1), км/с",
        r"$\varphi_0^*$ (V1), $^\circ$",
        r"дотичний старт, км/с",
        r"$\Delta v^*$ (V3), км/с",
        "Дата старту (V3)",
    ]
    body = []
    for dt in TABLE_DT:
        d3 = _v3_date(v3f, dt)
        v3_dv = at(v3f, dt)
        date = "---" if d3 is None else fmt_date(d3[0]) + ("*" if d3[1] else "")
        body.append(
            [
                fmt(dt, 0),
                fmt(at(v1f, dt), 3),
                fmt(at(v1f, dt, "phi0") / DEG, 1),
                fmt(at(tangent, dt), 3) if np.isfinite(at(tangent, dt)) else "---",
                fmt(v3_dv, 3) if np.isfinite(v3_dv) else "---",
                date,
            ]
        )
    return results.to_latex_table(
        body,
        header,
        r"Найменші витрати $\Delta v^*$ для заданої тривалості перельоту "
        r"(* --- найкраща дата на межі вікна пошуку)",
        "tab:task6-time-vs-cost",
        "task6_time_vs_cost",
        out,
    )


def num(x, digits=3):
    return fmt(x, digits, latex=False)


def log_text(v1f, v3f, tangent, step, n3) -> str:
    lines = [
        "Пункт 6. Взаємозв'язок тривалості перельоту й витрат (фронт Парето)",
        "",
        "Налаштування:",
        f"  V1: dt від {num(V1_DT[0], 0)} до {num(V1_DT[1], 0)} діб з кроком {num(step, 0)}; "
        "мінімум за фазовим кутом",
        f"  V3: сітка {n3} x {n3} (вікно 2026 р.), мінімум за датою старту + уточнення Брента",
        "",
    ]
    for name, front in (("V1", v1f), ("V3", v3f)):
        dt0, dv0 = cheapest(front)
        lines.append(f"{name}: найдешевший переліт {num(dt0 / DAY, 1)} діб, {num(dv0)} км/с")
        for s in SAVINGS:
            dv = at(front, dt0 / DAY - s)
            if np.isfinite(dv):
                lines.append(
                    f"  на {num(s, 0)} діб коротше: {num(dv)} км/с "
                    f"(+{num((dv - dv0) * 1e3, 0)} м/с, {num((dv - dv0) * 1e3 / s, 1)} м/с за добу)"
                )
        lines.append("")
    lines += [
        "Таблиця:",
        "  dt, діб   V1 dv*   V1 phi0*   дотичний   V3 dv*   дата V3",
    ]
    for dt in TABLE_DT:
        d3 = _v3_date(v3f, dt)
        date = "-" if d3 is None else fmt_date(d3[0]) + ("*" if d3[1] else "")
        lines.append(
            f"  {num(dt, 0):>7s}   {num(at(v1f, dt)):>6s}   "
            f"{num(at(v1f, dt, 'phi0') / DEG, 1):>7s}   "
            f"{num(at(tangent, dt)):>8s}   {num(at(v3f, dt)):>6s}   {date}"
        )
    if any((d := _v3_date(v3f, dt)) is not None and d[1] for dt in TABLE_DT):
        lines.append("  (* найкраща дата на межі вікна пошуку V3)")
    return "\n".join(lines)


def main(quick: bool = False, out: Path | None = None, refresh: bool = False) -> dict[str, Path]:
    """Compute and write all outputs; return their paths."""
    plotting.setup_style()
    mode = "quick" if quick else "full"
    cache_dir = None if out is None else Path(out) / "cache"

    v1 = V1AnalyticModel()
    v1f = v1_front(v1, V1_STEP[mode], cache_dir, refresh)
    tangent = tangent_family(v1)

    v3 = V3PatchedModel()
    n3 = V3_GRID_N[mode]
    grid3 = grids.v3_porkchop(v3, n3, cache_dir, refresh)
    v3f = v3_front(v3, grid3, n3, cache_dir, refresh)

    text = log_text(v1f, v3f, tangent, V1_STEP[mode], n3)
    paths = {
        "time_vs_cost": plot_front(v1f, v3f, tangent, out),
        "table": table(v1f, v3f, tangent, out),
        "log": results.write_text("task6_time_vs_cost", text, out),
    }
    print(text)
    print()
    for path in paths.values():
        print(f"-> {path}")
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="coarse grids for a fast check")
    parser.add_argument("--out", type=Path, help="write all outputs to this directory")
    parser.add_argument("--refresh", action="store_true", help="recompute cached results")
    args = parser.parse_args()
    main(quick=args.quick, out=args.out, refresh=args.refresh)
