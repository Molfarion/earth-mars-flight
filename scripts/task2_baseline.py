"""Task 2: the baseline Earth -> Mars trajectory.

Stage 3: model V1 only (circular coplanar orbits, Hohmann transfer in the
2026 window). V2-V4 columns are added to the same table in later stages.

Outputs (default locations, or all in --out):
    docs/images/v1_baseline_trajectory.pdf   transfer in the ecliptic plane
    docs/images/v1_porkchop.pdf              total dv over (phase angle, time of flight)
    docs/tables/task2_baseline.tex           parameters of the baseline trajectory
    results/task2_baseline.txt               the same as text + run settings

Usage:
    uv run python scripts/task2_baseline.py [--quick] [--out DIR] [--refresh]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from marsflight import plotting, results
from marsflight.constants import AU, DAY, DEG, R_EARTH, R_MARS
from marsflight.models.v1_analytic import V1AnalyticModel
from marsflight.results import fmt

# Porkchop grid of V1 (MODEL-V1-ANALYTIC.md §6.1): phase angle, deg x time of flight, days
PHI0_RANGE = (-60.0, 120.0)
DT_RANGE = (80.0, 450.0)
GRID_N = {"quick": 31, "full": 121}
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


def plot_trajectory(model, sol, out):
    fig, ax = plt.subplots(figsize=plotting.SQUARE)
    plotting.plot_transfer_2d(ax, model, sol)
    return plotting.save(fig, "v1_baseline_trajectory", out)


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


def extra_rows(model, sol):
    """Rows specific to the Hohmann transfer of V1 (LaTeX)."""
    h = model.hohmann
    return [
        [r"Фазовий кут $\varphi_0$", r"$^\circ$", fmt(model.phase(sol.t0) / DEG, 1)],
        [r"Кутова дальність $\Delta\theta$", r"$^\circ$", fmt(180.0, 1)],
        [r"Велика піввісь $a$", "а.о.", fmt(h.a / AU, 4)],
        [r"Ексцентриситет $e$", "", fmt(h.e, 4)],
    ]


def log_text(model, sol, grid, n) -> str:
    """Plain-text log (cp1251-safe: no Greek letters, it is also printed)."""
    h = model.hohmann
    i, j = np.unravel_index(np.nanargmin(grid["dv_total"]), grid["dv_total"].shape)

    def num(x, digits):
        return fmt(x, digits, latex=False)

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
    ]
    return "\n".join(lines)


def main(quick: bool = False, out: Path | None = None, refresh: bool = False) -> dict[str, Path]:
    """Compute and write all outputs; return their paths."""
    plotting.setup_style()
    model = V1AnalyticModel()
    sol = model.baseline()
    n = GRID_N["quick" if quick else "full"]
    grid = porkchop_grid(model, n, None if out is None else Path(out) / "cache", refresh)

    text = log_text(model, sol, grid, n)
    paths = {
        "trajectory": plot_trajectory(model, sol, out),
        "porkchop": plot_porkchop(model, grid, out),
        "table": results.solution_table(
            [sol],
            "Параметри базової траєкторії",
            "tab:task2-baseline",
            "task2_baseline",
            out,
            extra_rows=extra_rows(model, sol),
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
