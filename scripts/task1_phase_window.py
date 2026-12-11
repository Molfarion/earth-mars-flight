"""Task 1: can we fly to Mars, depending on the mutual position of the planets?

The mutual position is the phase angle phi0 = lambda_Mars - lambda_Earth at
departure. Three views:
    V1  Phi(phi0) = min over the flight time of the total dv (MODEL-V1 eq. 6.1);
        the phase angles with Phi <= dv_max and the window length (eq. 6.2);
    V2  (a) a fixed Hohmann impulse along Earth's velocity, launched at various
        phi0: closest approach to Mars d_min (MODEL-V2 eq. 6.1) against the radius
        of Mars' sphere of influence; (b) the same transfers retargeted to the
        Mars periapsis: total dv compared with V1;
    V3  the same Phi over the real 2026 window (Standish orbits), with the phase
        angle from true longitudes.

Outputs (default locations, or all in --out):
    docs/images/task1_phase_dv.pdf          Phi(phi0): V1 curve, V3 2026, V2 points
    docs/images/task1_miss_distance.pdf     V2: d_min(phi0) with the SOI radius
    docs/images/task1_tangent_frames.pdf    V2: three fixed-impulse flights
    docs/tables/task1_phase_window.tex      windows for several dv budgets, V1 / V2 / V3
    results/task1_phase_window.txt          the same as text + run settings

Usage:
    uv run python scripts/task1_phase_window.py [--quick] [--out DIR] [--refresh]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from marsflight import grids, plotting, results
from marsflight.constants import AU, DAY, DEG, R_MARS
from marsflight.models.v1_analytic import V1AnalyticModel
from marsflight.models.v2_planar import V2PlanarModel
from marsflight.models.v3_patched import V3PatchedModel
from marsflight.porkchop import best_per_departure, interval_below, phase_angle
from marsflight.results import fmt, fmt_date
from marsflight.targeting import SOI_MARS

DV_BUDGETS = (5.8, 6.0, 6.5, 7.0)  # km/s
DV_MARGIN = 0.3  # km/s above each model's own optimum: the adopted launch window
PROFILE_N = {"quick": 46, "full": 181}  # V1 phase angles over grids.V1_PHI0_RANGE
V3_GRID_N = {"quick": 25, "full": 121}
MISS_RANGE = (30.0, 60.0)  # deg, V2 fixed-impulse scan
MISS_STEP = {"quick": 0.5, "full": 0.1}  # deg
RETARGET_OFFSETS = {"quick": (-8.0, 0.0, 8.0), "full": (-12.0, -8.0, -4.0, 0.0, 4.0, 8.0, 12.0)}
FRAME_OFFSETS = (-6.0, 0.0, 6.0)  # deg from the Hohmann phase


# ---------------------------------------------------------------------------
# Computations
# ---------------------------------------------------------------------------


def window_start(v1: V1AnalyticModel) -> float:
    """Search dates from half a synodic period before V1's 2026 window."""
    return v1.baseline().t0 - 0.5 * v1.synodic_period()


def date_of_phase(v1: V1AnalyticModel, phi):
    """Date in the 2026 window with phase angle phi (rad); phi decreases with time."""
    return v1.baseline().t0 + (phi - v1.hohmann_phase()) / v1.phase_rate


def miss_scan(v2: V2PlanarModel, step: float, cache_dir, refresh) -> dict:
    """d_min(phi0) of the fixed Hohmann impulse (V2, task 1a), cached."""
    phi = np.arange(MISS_RANGE[0], MISS_RANGE[1] + 0.5 * step, step)
    t_from = window_start(v2.v1)

    def compute():
        flights = [v2.tangent_launch(p * DEG, t_from) for p in phi]
        return {
            "phi0": phi * DEG,
            "d_min": np.array([f.d_min for f in flights]),
            "t0": np.array([f.t0 for f in flights]),
        }

    params = {"model": "V2", "phi0": [*MISS_RANGE, step], "r_park": v2.r_park}
    return results.cached("v2_miss_distance", compute, params, out_dir=cache_dir, refresh=refresh)


def retarget(v2: V2PlanarModel, offsets, cache_dir, refresh) -> dict:
    """V2 transfers retargeted to the Mars periapsis at V1's optimal dt (task 1b), cached."""
    v1 = v2.v1
    phi = v1.hohmann_phase() + np.asarray(offsets) * DEG

    def compute():
        rows = []
        for p in phi:
            best = v1.optimal_for_phase(p)
            t0 = v1.time_of_phase(p, window_start(v1))
            sol = v2.solve(t0, best["dt"]).solution
            rows.append((p, best["dt"], best["dv_total"], sol.dv_total))
        return dict(zip(("phi0", "dt", "dv_v1", "dv_v2"), np.array(rows).T, strict=True))

    params = {
        "model": "V2",
        "offsets": list(offsets),
        "r_park": v2.r_park,
        "r_target": v2.r_target,
        "e_target": v2.e_target,
    }
    return results.cached("v2_retarget", compute, params, out_dir=cache_dir, refresh=refresh)


def v3_profile(v3: V3PatchedModel, grid) -> dict:
    """Phi(t0) on the V3 grid (eq. 6.4) with the true-longitude phase angle of each date."""
    phi = best_per_departure(grid)
    return {**phi, "phi0": phase_angle(v3.eph, grid["t0"])}


def budget_rows(v1, profile, v3_phi, miss, sol3) -> list[dict]:
    """Windows for each dv budget: V1 phase interval, length and dates; V3 dates.

    The first row is the adopted window: each model's own optimum + DV_MARGIN.
    """
    margin = (v1.baseline().dv_total + DV_MARGIN, sol3.dv_total + DV_MARGIN)
    rows = []
    for dv_max, (dv1, dv3) in [(None, margin), *((dv, (dv, dv)) for dv in DV_BUDGETS)]:
        w1 = v1.phase_window(profile, dv1)
        w3 = interval_below(v3_phi["t0"], v3_phi["dv_total"], dv3)
        rows.append(
            {
                "kind": "margin" if dv_max is None else "budget",
                "dv_max": dv_max,
                "phi": w1,
                "days": None if w1 is None else v1.window_duration(w1) / DAY,
                "dates": None
                if w1 is None
                else (date_of_phase(v1, w1[1]), date_of_phase(v1, w1[0])),
                "v3_dates": w3,
                "v3_cut": w3 is not None
                and (w3[0] <= v3_phi["t0"][0] or w3[1] >= v3_phi["t0"][-1]),
            }
        )
    soi = interval_below(miss["phi0"], miss["d_min"], SOI_MARS)
    rows.append(
        {
            "kind": "soi",
            "dv_max": None,
            "phi": soi,
            "days": None if soi is None else v1.window_duration(soi) / DAY,
            "dates": None
            if soi is None
            else (date_of_phase(v1, soi[1]), date_of_phase(v1, soi[0])),
            "v3_dates": None,
            "v3_cut": False,
        }
    )
    return rows


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def plot_phase_dv(v1, profile, v3_phi, retargeted, window, v3, out):
    fig, ax = plt.subplots(figsize=plotting.FULL)
    if window is not None:  # adopted V3 window
        edges = [phase_angle(v3.eph, t) / DEG for t in window]
        ax.axvspan(min(edges), max(edges), color=plotting.COLORS["earth"], alpha=0.1, lw=0)
    phi1 = profile["phi0"] / DEG
    ax.plot(phi1, profile["dv_total"], color=plotting.INK, lw=1.8, label="V1 (колові орбіти)")
    ax.plot(
        v3_phi["phi0"] / DEG,
        v3_phi["dv_total"],
        color=plotting.COLORS["earth"],
        lw=1.8,
        label="V3 (Standish, 2026 р.)",
    )
    ax.plot(
        retargeted["phi0"] / DEG,
        retargeted["dv_v2"],
        "o",
        ms=6,
        color=plotting.COLORS["mars"],
        mec="white",
        mew=1.0,
        zorder=5,
        label="V2 (чисельна, прицілена)",
    )
    for dv in DV_BUDGETS:
        ax.axhline(dv, color=plotting.INK_SECONDARY, lw=0.6, ls="--", zorder=1)
        ax.annotate(
            f"{plotting.comma(dv)} км/с",
            (1.0, dv),
            xycoords=("axes fraction", "data"),
            xytext=(-4, 2),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=7,
            color=plotting.INK_SECONDARY,
        )
    ax.axvline(v1.hohmann_phase() / DEG, color=plotting.INK_SECONDARY, lw=0.6, ls=":")
    ax.annotate(
        r"$\varphi_H$",
        (v1.hohmann_phase() / DEG, 1.0),
        xycoords=("data", "axes fraction"),
        xytext=(3, -12),
        textcoords="offset points",
        color=plotting.INK,
    )
    ax.set_xlim(-10, 110)
    ax.set_ylim(5.5, 9.0)
    ax.set_xlabel(r"Фазовий кут при старті $\varphi_0$, °")
    ax.set_ylabel(r"$\Phi(\varphi_0) = \min_{\Delta t} \Delta v_\Sigma$, км/с")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    return plotting.save(fig, "task1_phase_dv", out)


def plot_miss_distance(v1, miss, out):
    fig, ax = plt.subplots(figsize=plotting.FULL)
    phi = miss["phi0"] / DEG
    ax.semilogy(phi, miss["d_min"], color=plotting.INK, lw=1.8)
    soi = interval_below(miss["phi0"], miss["d_min"], SOI_MARS)
    if soi is not None:
        ax.axvspan(soi[0] / DEG, soi[1] / DEG, color=plotting.COLORS["mars"], alpha=0.15, lw=0)
    for level, label in ((SOI_MARS, "сфера дії Марса"), (R_MARS, "радіус Марса")):
        ax.axhline(level, color=plotting.COLORS["mars"], lw=1.0, ls="--")
        ax.annotate(
            label,
            (MISS_RANGE[0], level),
            xytext=(4, 3),
            textcoords="offset points",
            fontsize=8,
            color=plotting.INK,
        )
    ax.axvline(v1.hohmann_phase() / DEG, color=plotting.INK_SECONDARY, lw=0.6, ls=":")
    ax.set_xlim(*MISS_RANGE)
    ax.set_xlabel(r"Фазовий кут при старті $\varphi_0$, °")
    ax.set_ylabel(r"Найменша відстань до Марса $d_{\min}$, км")
    return plotting.save(fig, "task1_miss_distance", out)


def plot_tangent_frames(v2, out):
    v1 = v2.v1
    fig, axes = plt.subplots(1, 3, figsize=(plotting.TEXT_WIDTH, 2.4), sharey=True)
    for ax, offset in zip(axes, FRAME_OFFSETS, strict=True):
        phi = v1.hohmann_phase() + offset * DEG
        flight = v2.tangent_launch(phi, window_start(v1))
        for body in ("earth", "mars"):
            a = np.linspace(0, 2 * np.pi, 361)
            r = v1.r_e if body == "earth" else v1.r_m
            ax.plot(r / AU * np.cos(a), r / AU * np.sin(a), color=plotting.ORBIT, lw=0.7)
        path = flight.trajectory.r(np.linspace(flight.t0, flight.t_min, 300)) / AU
        ax.plot(path[:, 0], path[:, 1], color=plotting.INK, lw=1.4)
        sc = path[-1]
        m = v1.eph.state("mars", flight.t_min)[0] / AU
        e0 = v1.eph.state("earth", flight.t0)[0] / AU
        ax.plot(0, 0, "o", ms=6, color=plotting.COLORS["sun"], mec=plotting.INK_SECONDARY, mew=0.5)
        ax.plot(*e0[:2], "o", ms=6, color=plotting.COLORS["earth"], mec="white", mew=1.0)
        ax.plot(*m[:2], "o", ms=7, color=plotting.COLORS["mars"], mec="white", mew=1.0, zorder=5)
        ax.plot(*sc[:2], "o", ms=3, color=plotting.INK, zorder=6)
        ax.set_title(
            rf"$\varphi_0$ = {plotting.comma(phi / DEG)}°"
            + "\n"
            + rf"$d_{{\min}}$ = {plotting.comma(flight.d_min / 1e6, 2)} млн км",
            fontsize=8,
        )
        ax.set_aspect("equal")
        ax.set_xlim(-1.75, 1.75)
        ax.set_ylim(-1.75, 1.75)
        ax.set_xlabel("$x$, а.о.")
    axes[0].set_ylabel("$y$, а.о.")
    return plotting.save(fig, "task1_tangent_frames", out)


# ---------------------------------------------------------------------------
# Table and log
# ---------------------------------------------------------------------------


def _deg(x, digits=1):
    return fmt(x / DEG, digits)


def _dates(pair, latex=True, cut=False):
    if pair is None:
        return "---" if latex else "-"
    dash = "--" if latex else "-"
    mark = "*" if cut else ""
    return f"{fmt_date(pair[0])}{dash}{fmt_date(pair[1])}{mark}"


def table(rows, out):
    header = [
        r"$\Delta v_{\max}$, км/с",
        r"$\varphi_0$ (V1), $^\circ$",
        r"$\tau$ (V1), доби",
        "Дати (V1)",
        "Дати (V3)",
    ]
    body = []
    for r in rows:
        first = {
            "margin": rf"$\Delta v_\Sigma^* + {fmt(DV_MARGIN, 1)}$",
            "soi": r"$d_{\min} < r_{SOI}$ (V2)",
        }.get(r["kind"]) or fmt(r["dv_max"], 1)
        phi = "---" if r["phi"] is None else f"{_deg(r['phi'][0])}--{_deg(r['phi'][1])}"
        days = "---" if r["days"] is None else fmt(r["days"], 0)
        body.append([first, phi, days, _dates(r["dates"]), _dates(r["v3_dates"], cut=r["v3_cut"])])
    return results.to_latex_table(
        body,
        header,
        "Допустимі фазові кути та вікна старту 2026 р. залежно від бюджету "
        r"$\Delta v_\Sigma$ (перший рядок: оптимум кожної моделі плюс запас; останній: "
        "потрапляння у сферу дії Марса без прицілювання)",
        "tab:task1-phase-window",
        "task1_phase_window",
        out,
    )


def num(x, digits=3):
    return fmt(x, digits, latex=False)


def log_text(v1, profile, rows, miss, retargeted, v3, sol3, n_profile, n3, step) -> str:
    k = int(np.nanargmin(profile["dv_total"]))
    windows = v1.hohmann_windows(n=3)
    lines = [
        "Пункт 1. Можливість перельоту залежно від взаємного положення планет",
        "",
        "Налаштування:",
        f"  V1: Phi(phi0) у {n_profile} точках, phi0 від {num(grids.V1_PHI0_RANGE[0], 0)} до "
        f"{num(grids.V1_PHI0_RANGE[1], 0)} град, dt від {num(grids.V1_DT_RANGE[0], 0)} до "
        f"{num(grids.V1_DT_RANGE[1], 0)} діб",
        f"  V2: фіксований імпульс Гомана, phi0 від {num(MISS_RANGE[0], 0)} до "
        f"{num(MISS_RANGE[1], 0)} град з кроком {num(step, 2)} град",
        f"  V3: сітка {n3} x {n3}, вікно {fmt_date(v3.window[0])}-{fmt_date(v3.window[1])}",
        "",
        "V1:",
        f"  синодичний період          : {num(v1.synodic_period() / DAY, 1)} діб",
        f"  швидкість зміни phi        : {num(v1.phase_rate / DEG * DAY, 4)} град/добу",
        f"  фазовий кут Гомана phi_H   : {num(v1.hohmann_phase() / DEG, 2)} град",
        f"  min Phi на сітці           : {num(profile['dv_total'][k])} км/с "
        f"при phi0 = {num(profile['phi0'][k] / DEG, 1)} град",
        "  найближчі вікна Гомана     : " + ", ".join(fmt_date(t) for t in windows),
        "",
        "Вікна для бюджетів dv (V1: інтервал phi0, тривалість, дати 2026; V3: дати 2026):",
    ]
    for r in rows:
        name = {
            "margin": f"dv <= dv* + {num(DV_MARGIN, 1)} км/с",
            "soi": "d_min < r_SOI (V2)",
        }.get(r["kind"]) or f"dv <= {num(r['dv_max'], 1)} км/с"
        phi = (
            "-"
            if r["phi"] is None
            else f"{num(r['phi'][0] / DEG, 1)}..{num(r['phi'][1] / DEG, 1)} град"
        )
        days = "-" if r["days"] is None else f"{num(r['days'], 1)} діб"
        v3d = _dates(r["v3_dates"], latex=False, cut=r["v3_cut"])
        lines.append(
            f"  {name:20s}: {phi:22s} {days:10s} V1 {_dates(r['dates'], latex=False)}; V3 {v3d}"
        )
    if any(r["v3_cut"] for r in rows):
        lines.append("  (* вікно обрізане межею сітки V3)")
    lines += [
        "",
        "V2, фіксований імпульс (найменша відстань до Марса):",
        f"  радіус сфери дії Марса     : {num(SOI_MARS / 1e3, 1)} тис. км",
        f"  min d_min                  : {num(np.min(miss['d_min']) / 1e3, 1)} тис. км "
        f"при phi0 = {num(miss['phi0'][np.argmin(miss['d_min'])] / DEG, 2)} град",
        "",
        "V2, переприцілені перельоти (dt з V1):",
        "  phi0, град   dt, діб   dv V1, км/с   dv V2, км/с   V2 - V1, м/с",
    ]
    for p, dt, a, b in zip(*(retargeted[k] for k in ("phi0", "dt", "dv_v1", "dv_v2")), strict=True):
        lines.append(
            f"  {num(p / DEG, 1):>9s}   {num(dt / DAY, 1):>7s}   {num(a, 4):>11s}   "
            f"{num(b, 4):>11s}   {num((b - a) * 1e3, 1):>12s}"
        )
    lines += [
        "",
        "V3 (2026):",
        f"  оптимум                    : {fmt_date(sol3.t0)}, dv {num(sol3.dv_total)} км/с, "
        f"phi0 = {num(phase_angle(v3.eph, sol3.t0) / DEG, 1)} град",
    ]
    window = rows[0]["v3_dates"]
    if window is not None:
        phi = [num(phase_angle(v3.eph, t) / DEG, 1) for t in window]
        lines.append(
            f"  прийняте вікно старту      : {_dates(window, latex=False)} "
            f"({num((window[1] - window[0]) / DAY, 0)} діб), dv <= "
            f"{num(sol3.dv_total + DV_MARGIN)} км/с, phi0 від {phi[0]} до {phi[1]} град"
        )
    return "\n".join(lines)


def main(quick: bool = False, out: Path | None = None, refresh: bool = False) -> dict[str, Path]:
    """Compute and write all outputs; return their paths."""
    plotting.setup_style()
    mode = "quick" if quick else "full"
    cache_dir = None if out is None else Path(out) / "cache"

    v1 = V1AnalyticModel()
    profile = grids.v1_phase_profile(v1, PROFILE_N[mode], cache_dir, refresh)

    v2 = V2PlanarModel()
    miss = miss_scan(v2, MISS_STEP[mode], cache_dir, refresh)
    retargeted = retarget(v2, RETARGET_OFFSETS[mode], cache_dir, refresh)

    v3 = V3PatchedModel()
    grid3 = grids.v3_porkchop(v3, V3_GRID_N[mode], cache_dir, refresh)
    v3_phi = v3_profile(v3, grid3)
    sol3 = v3.optimum(grid3)

    rows = budget_rows(v1, profile, v3_phi, miss, sol3)
    text = log_text(
        v1,
        profile,
        rows,
        miss,
        retargeted,
        v3,
        sol3,
        PROFILE_N[mode],
        V3_GRID_N[mode],
        MISS_STEP[mode],
    )
    paths = {
        "phase_dv": plot_phase_dv(v1, profile, v3_phi, retargeted, rows[0]["v3_dates"], v3, out),
        "miss_distance": plot_miss_distance(v1, miss, out),
        "tangent_frames": plot_tangent_frames(v2, out),
        "table": table(rows, out),
        "log": results.write_text("task1_phase_window", text, out),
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
