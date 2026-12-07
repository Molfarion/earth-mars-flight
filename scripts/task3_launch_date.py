"""Task 3: how the departure date changes the trajectory and the encounter.

For each departure date of the 2026 window the best transfer (minimum total dv
over the time of flight) is found, and its parameters are followed in time:
total dv, time of flight, arrival v_inf, transfer angle, flight-path angle at
arrival gamma_2 and the Earth-Mars distance at arrival (radio link, MODEL-V1
eq. 6.3).
    V1  circular orbits: the best transfer depends only on the phase angle,
        Phi(phi(t1)) (MODEL-V1 §6.3);
    V3  Standish orbits: min over dt at each date (MODEL-V3 eq. 6.4); the best
        type (I / II) may switch, and the time of flight jumps with it.

Outputs (default locations, or all in --out):
    docs/images/task3_launch_date.pdf    six parameters against the departure date, V1 and V3
    docs/tables/task3_launch_date.tex    parameters for departures 30 days around the V3 optimum
    results/task3_launch_date.txt        the same as text, cost of a delay, type switches

Usage:
    uv run python scripts/task3_launch_date.py [--quick] [--out DIR] [--refresh]
"""

import argparse
from datetime import datetime
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from marsflight import plotting, results
from marsflight.constants import DAY, DEG
from marsflight.lambert import transfer_angle
from marsflight.models.v1_analytic import DT_SEARCH as V1_DT_RANGE
from marsflight.models.v1_analytic import V1AnalyticModel
from marsflight.models.v3_patched import V3PatchedModel
from marsflight.results import fmt, fmt_date
from marsflight.timeutil import datetime_from_t, t_from_datetime

DATES = (t_from_datetime(datetime(2026, 9, 1)), t_from_datetime(datetime(2027, 1, 31)))
DATE_STEP = {"quick": 5.0, "full": 1.0}  # days
TABLE_OFFSETS = (-30, -20, -10, 0, 10, 20, 30)  # days from the V3 optimum
FIT_HALF_WIDTH = 15.0  # days: quadratic fit of dv around each optimum
JUMP = 20 * DAY  # a change of the best dt larger than this between dates is a type switch

FIELDS = ("t0", "dt", "dv_total", "dv_dep", "dv_arr", "v_inf_arr", "c3", "dtheta", "gamma2", "d_em")


# ---------------------------------------------------------------------------
# Computations
# ---------------------------------------------------------------------------


def best_v1(model: V1AnalyticModel, t0: float):
    """V1: the best transfer for the phase angle of t0, as a dated solution."""
    best = model.optimal_for_phase(model.phase(t0), V1_DT_RANGE)
    return model.solve(t0, best["dt"])


def best_v3(model: V3PatchedModel, t0: float):
    return model.best_for_departure(t0)


def conditions(model, sol) -> dict[str, float]:
    """Parameters of a transfer, including the encounter (gamma_2, Earth-Mars distance)."""
    r2, v2 = sol.r2, sol.v2
    r_e, _ = model.eph.state("earth", sol.t_arr)
    r_m, _ = model.eph.state("mars", sol.t_arr)
    return {
        "t0": sol.t0,
        "dt": sol.dt,
        "dv_total": sol.dv_total,
        "dv_dep": sol.dv_dep,
        "dv_arr": sol.dv_arr,
        "v_inf_arr": float(np.linalg.norm(sol.v_inf_arr)),
        "c3": sol.c3,
        "dtheta": float(transfer_angle(sol.r1, sol.r2)),
        # flight-path angle: angle between the velocity and the local horizontal
        "gamma2": float(np.arcsin(r2 @ v2 / (np.linalg.norm(r2) * np.linalg.norm(v2)))),
        "d_em": float(np.linalg.norm(r_m - r_e)),
    }


def profile(model, best, step: float, cache_dir, refresh) -> dict:
    """Best transfer for each departure date over DATES, cached."""
    t0s = np.arange(DATES[0], DATES[1] + 0.5 * step * DAY, step * DAY)

    def compute():
        rows = [conditions(model, best(model, t)) for t in t0s]
        return {k: np.array([r[k] for r in rows]) for k in FIELDS}

    params = {
        "model": model.name,
        "eph": type(model.eph).__name__,
        "dates": [*DATES, step],
        "r_park": model.r_park,
        "r_target": model.r_target,
        "e_target": model.e_target,
    }
    name = f"{model.name.lower()}_launch_date"
    return results.cached(name, compute, params, out_dir=cache_dir, refresh=refresh)


def quadratic_cost(prof, t_opt: float) -> float:
    """k in dv ~ dv* + k (t - t*)^2 near the optimum, km/s per day^2."""
    x = (prof["t0"] - t_opt) / DAY
    near = np.abs(x) <= FIT_HALF_WIDTH
    return float(np.polyfit(x[near], prof["dv_total"][near], 2)[0])


def type_switches(prof) -> list[float]:
    """Dates where the best dt jumps (the best transfer changes type)."""
    k = np.nonzero(np.abs(np.diff(prof["dt"])) > JUMP)[0]
    return [0.5 * (prof["t0"][i] + prof["t0"][i + 1]) for i in k]


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------


def _broken(prof, key, scale):
    """Values with NaN inserted at type switches, so lines do not join across a jump."""
    y = prof[key] / scale
    x = prof["t0"]
    cut = np.nonzero(np.abs(np.diff(prof["dt"])) > JUMP)[0] + 1
    return np.insert(x, cut, np.nan), np.insert(y, cut, np.nan)


PANELS = (
    ("dv_total", 1.0, r"$\Delta v_\Sigma$, км/с"),
    ("dt", DAY, r"$\Delta t$, доби"),
    ("v_inf_arr", 1.0, r"$v_{\infty,a}$, км/с"),
    ("dtheta", DEG, r"$\Delta\theta$, °"),
    ("gamma2", DEG, r"$\gamma_2$, °"),
    ("d_em", 1e6, r"$d_{EM}(t_2)$, млн км"),
)


def plot_launch_date(profiles, optima, out):
    fig, axes = plt.subplots(3, 2, figsize=(plotting.TEXT_WIDTH, 6.6), sharex=True)
    styles = {
        "V1": {"color": plotting.INK, "label": "V1 (колові орбіти)"},
        "V3": {"color": plotting.COLORS["earth"], "label": "V3 (Standish)"},
    }
    for ax, (key, scale, label) in zip(axes.flat, PANELS, strict=True):
        for name, prof in profiles.items():
            x, y = _broken(prof, key, scale)
            dates = [np.nan if np.isnan(t) else mdates.date2num(datetime_from_t(t)) for t in x]
            ax.plot(dates, y, lw=1.6, **styles[name])
        for name, sol in optima.items():
            ax.axvline(
                mdates.date2num(datetime_from_t(sol.t0)),
                color=styles[name]["color"],
                lw=0.6,
                ls=":",
            )
        ax.set_ylabel(label)
    axes[0, 0].set_ylim(5.5, 8.5)
    for ax in axes[-1]:
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m.%y"))
        ax.set_xlabel("Дата старту")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False
    )
    fig.tight_layout()
    return plotting.save(fig, "task3_launch_date", out)


# ---------------------------------------------------------------------------
# Table and log
# ---------------------------------------------------------------------------


def table_rows(v1, v3, t_opt):
    rows = []
    for offset in TABLE_OFFSETS:
        t0 = t_opt + offset * DAY
        c3 = conditions(v3, best_v3(v3, t0))
        c1 = conditions(v1, best_v1(v1, t0))
        rows.append((offset, c3, c1))
    return rows


def table(rows, out):
    header = [
        "Дата старту",
        r"$\delta t_1$, доби",
        r"$\Delta t$, доби",
        r"$\Delta v_\Sigma$ (V3), км/с",
        r"$\Delta v_\Sigma$ (V1), км/с",
        r"$v_{\infty,a}$, км/с",
        r"$\Delta\theta$, $^\circ$",
        r"$d_{EM}(t_2)$, млн км",
    ]
    body = [
        [
            fmt_date(c3["t0"]),
            "0" if offset == 0 else f"{offset:+d}".replace("-", "$-$"),
            fmt(c3["dt"] / DAY, 0),
            fmt(c3["dv_total"], 3),
            fmt(c1["dv_total"], 3),
            fmt(c3["v_inf_arr"], 2),
            fmt(c3["dtheta"] / DEG, 1),
            fmt(c3["d_em"] / 1e6, 0),
        ]
        for offset, c3, c1 in rows
    ]
    return results.to_latex_table(
        body,
        header,
        r"Вплив дати старту на найкращий переліт (V3; для порівняння $\Delta v_\Sigma$ у V1)",
        "tab:task3-launch-date",
        "task3_launch_date",
        out,
    )


def num(x, digits=3):
    return fmt(x, digits, latex=False)


def log_text(profiles, optima, rows, step) -> str:
    lines = [
        "Пункт 3. Вплив моменту старту на траєкторію й умови зустрічі",
        "",
        "Налаштування:",
        f"  дати старту: {fmt_date(DATES[0])}-{fmt_date(DATES[1])} з кроком {num(step, 0)} діб;",
        "  для кожної дати найкращий переліт (min dv_sum за dt);",
        f"  dt: V1 {num(V1_DT_RANGE[0] / DAY, 0)}-{num(V1_DT_RANGE[1] / DAY, 0)} діб, "
        f"V3 {num(V3PatchedModel().dt_range[0] / DAY, 0)}-"
        f"{num(V3PatchedModel().dt_range[1] / DAY, 0)} діб",
        "",
    ]
    for name, prof in profiles.items():
        sol = optima[name]
        k = quadratic_cost(prof, sol.t0)
        lines += [
            f"{name}:",
            f"  оптимальна дата           : {fmt_date(sol.t0)}, dv {num(sol.dv_total)} км/с, "
            f"dt {num(sol.dt / DAY, 1)} діб",
            f"  ціна зсуву (dv ~ dv* + k dt1^2, |dt1| <= {num(FIT_HALF_WIDTH, 0)} діб): "
            f"k = {num(k * 1e3, 3)} м/с/доба^2",
            f"    зсув на 5 / 10 діб      : +{num(k * 25 * 1e3, 1)} / +{num(k * 100 * 1e3, 1)} м/с",
        ]
        switches = type_switches(prof)
        if switches:
            lines.append(
                "  стрибок найкращої dt (зміна типу / гілки): "
                + ", ".join(fmt_date(t) for t in switches)
            )
        i, j = np.argmin(prof["d_em"]), np.argmax(prof["d_em"])
        lines.append(
            f"  d_EM при прибутті         : від {num(prof['d_em'][i] / 1e6, 0)} до "
            f"{num(prof['d_em'][j] / 1e6, 0)} млн км"
        )
        lines.append("")
    lines += [
        "Старти навколо оптимуму V3:",
        "  дата         зсув   dt, діб  dv V3   dv V1   v_inf_a  dtheta  gamma2  d_EM, млн км",
    ]
    for offset, c3, c1 in rows:
        lines.append(
            f"  {fmt_date(c3['t0'])}  {offset:+4d}  {num(c3['dt'] / DAY, 1):>7s}  "
            f"{num(c3['dv_total']):>6s}  {num(c1['dv_total']):>6s}  {num(c3['v_inf_arr'], 2):>7s}  "
            f"{num(c3['dtheta'] / DEG, 1):>6s}  {num(c3['gamma2'] / DEG, 1):>6s}  "
            f"{num(c3['d_em'] / 1e6, 0):>6s}"
        )
    return "\n".join(lines)


def main(quick: bool = False, out: Path | None = None, refresh: bool = False) -> dict[str, Path]:
    """Compute and write all outputs; return their paths."""
    plotting.setup_style()
    mode = "quick" if quick else "full"
    cache_dir = None if out is None else Path(out) / "cache"
    step = DATE_STEP[mode]

    v1, v3 = V1AnalyticModel(), V3PatchedModel()
    profiles = {
        "V1": profile(v1, best_v1, step, cache_dir, refresh),
        "V3": profile(v3, best_v3, step, cache_dir, refresh),
    }
    optima = {"V1": v1.baseline(), "V3": v3.baseline()}
    rows = table_rows(v1, v3, optima["V3"].t0)

    text = log_text(profiles, optima, rows, step)
    paths = {
        "launch_date": plot_launch_date(profiles, optima, out),
        "table": table(rows, out),
        "log": results.write_text("task3_launch_date", text, out),
    }
    print(text)
    print()
    for path in paths.values():
        print(f"-> {path}")
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="coarse date step for a fast check")
    parser.add_argument("--out", type=Path, help="write all outputs to this directory")
    parser.add_argument("--refresh", action="store_true", help="recompute cached results")
    args = parser.parse_args()
    main(quick=args.quick, out=args.out, refresh=args.refresh)
