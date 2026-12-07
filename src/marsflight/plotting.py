"""Common plot style and reusable plots for the report (PDF via matplotlib).

- one style for every figure: sizes for an A4 text width, DejaVu fonts with
  Cyrillic (no LaTeX needed), embedded TrueType fonts, decimal comma on axes;
- colours by role: planets keep fixed hues, the spacecraft path is neutral ink,
  magnitudes (porkchop) use a single blue ramp from light to dark;
- plot functions take an ``ax`` and data in output units (AU, degrees, days),
  so the same functions serve V1 now and V3/V4 later.
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import ScalarFormatter

from marsflight import results
from marsflight.constants import AU

# ---------------------------------------------------------------------------
# Sizes (inches): A4 with ~2.5 cm margins gives a 16-16.5 cm text width
# ---------------------------------------------------------------------------

TEXT_WIDTH = 6.3
FULL = (TEXT_WIDTH, 3.9)  # one figure across the page
HALF = (TEXT_WIDTH / 2 - 0.05, 2.6)  # two figures side by side
SQUARE = (4.2, 4.2)  # orbit plots (equal aspect)

# ---------------------------------------------------------------------------
# Colours by role (reference data-viz palette, light surface)
# ---------------------------------------------------------------------------

INK = "#191919"  # text, spacecraft trajectory
INK_SECONDARY = "#666666"  # axis labels, secondary annotations
GRID = "#e4e4e4"
ORBIT = "#b4b4b4"  # planet orbits: recessive context

COLORS = {
    "earth": "#257de0",  # categorical slot 1 (blue)
    "mars": "#f47230",  # categorical slot 2 (orange)
    "spacecraft": INK,
    "sun": "#f2a600",
}

# Sequential ramp (blue, steps 100 -> 700): light = small, dark = large
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "marsflight_blue",
    ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
)

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

STYLE = {
    "figure.figsize": FULL,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],  # has Cyrillic, ships with matplotlib
    "mathtext.fontset": "dejavuserif",
    "font.size": 10,
    "axes.titlesize": 10,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.edgecolor": INK_SECONDARY,
    "axes.labelcolor": INK,
    "axes.linewidth": 0.6,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK_SECONDARY,
    "ytick.color": INK_SECONDARY,
    "xtick.labelcolor": INK,
    "ytick.labelcolor": INK,
    "lines.linewidth": 1.5,
    "lines.markersize": 6,
    "legend.frameon": False,
    "pdf.fonttype": 42,  # embed TrueType, not Type 3
    "ps.fonttype": 42,
    "axes.unicode_minus": True,
    "axes.formatter.use_mathtext": False,
}


def setup_style() -> None:
    """Apply the report style to matplotlib (call once at the start of a script)."""
    mpl.rcParams.update(STYLE)


class CommaFormatter(ScalarFormatter):
    """ScalarFormatter with a decimal comma (Ukrainian convention)."""

    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", ",")


def comma(x: float, digits: int = 1) -> str:
    """Number with a decimal comma for annotations and contour labels."""
    return f"{x:.{digits}f}".replace(".", ",").replace("-", "−")


def _use_comma(fig) -> None:
    """Swap default scalar tick formatters for the comma version (others are left as set)."""
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if type(axis.get_major_formatter()) is ScalarFormatter:
                axis.set_major_formatter(CommaFormatter())


def save(fig, name: str, out_dir: Path | None = None) -> Path:
    """Save <out_dir or docs/images/>/<name>.pdf with a decimal comma on the axes; close fig."""
    directory = Path(out_dir) if out_dir is not None else results.IMAGES_DIR
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.pdf"
    _use_comma(fig)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Heliocentric transfer in the ecliptic plane
# ---------------------------------------------------------------------------


def _orbit_points(eph, body: str, t0: float, n: int = 361) -> np.ndarray:
    """Positions over one period of ``body`` (an orbit of a CircularEphemeris-like source)."""
    period = 2 * np.pi / eph.mean_motion(body)
    r, _ = eph.state(body, t0 + np.linspace(0.0, period, n))
    return r / AU


def _angle_arc(ax, a_from: float, a_to: float, radius: float, label: str) -> None:
    """Arc from angle a_from to a_to (rad, counterclockwise if a_to > a_from) with a label."""
    a = np.linspace(a_from, a_to, 60)
    ax.plot(radius * np.cos(a), radius * np.sin(a), color=INK_SECONDARY, lw=0.8)
    mid = 0.5 * (a_from + a_to)
    ax.annotate(
        label,
        (1.18 * radius * np.cos(mid), 1.18 * radius * np.sin(mid)),
        ha="center",
        va="center",
        color=INK,
    )


def plot_transfer_2d(ax, model, sol, n_points: int = 300, phase_label: bool = True):
    """Transfer arc, planet orbits and positions at departure and arrival (x-y, AU).

    ``model`` provides ``eph`` (with ``mean_motion``) and ``trajectory(sol, n)``.
    Earth at departure, Mars at departure and at arrival are marked and labelled
    directly; the phase angle at departure is drawn as an arc.
    """
    eph = model.eph
    ax.plot(0, 0, "o", ms=9, color=COLORS["sun"], mec=INK_SECONDARY, mew=0.5, zorder=4)
    for body in ("earth", "mars"):
        xy = _orbit_points(eph, body, sol.t0)
        ax.plot(xy[:, 0], xy[:, 1], color=ORBIT, lw=0.8, zorder=1)

    path = model.trajectory(sol, n_points) / AU
    ax.plot(path[:, 0], path[:, 1], color=COLORS["spacecraft"], lw=1.8, zorder=3, label="КА")

    e0 = eph.state("earth", sol.t0)[0] / AU
    m0 = eph.state("mars", sol.t0)[0] / AU
    m1 = eph.state("mars", sol.t_arr)[0] / AU
    e1 = eph.state("earth", sol.t_arr)[0] / AU
    ring = {"mec": "white", "mew": 1.0, "zorder": 5}  # surface ring on overlapping marks
    ax.plot(*e0[:2], "o", ms=8, color=COLORS["earth"], label="Земля", **ring)
    ax.plot(*e1[:2], "o", ms=6, mfc="white", mec=COLORS["earth"], mew=1.2, zorder=5)
    ax.plot(*m0[:2], "o", ms=6, mfc="white", mec=COLORS["mars"], mew=1.2, zorder=5)
    ax.plot(*m1[:2], "o", ms=8, color=COLORS["mars"], label="Марс", **ring)

    def note(p, text, dx, dy):
        ax.annotate(text, p[:2], xytext=(dx, dy), textcoords="offset points", color=INK, fontsize=8)

    note(e0, r"Земля, $t_0$", 6, -12)
    note(m0, r"Марс, $t_0$", 6, 4)
    note(m1, r"Марс, $t_1$", 6, -12)
    note(e1, r"Земля, $t_1$", 6, 4)

    if phase_label:
        a_e = np.arctan2(e0[1], e0[0])
        a_m = a_e + np.angle(np.exp(1j * (np.arctan2(m0[1], m0[0]) - a_e)))  # shortest way
        _angle_arc(ax, a_e, a_m, 0.45, r"$\varphi_0$")
        for p in (e0, m0):
            ax.plot([0, p[0]], [0, p[1]], color=INK_SECONDARY, lw=0.5, ls=":", zorder=2)

    ax.set_aspect("equal")
    lim = 1.15 * max(np.abs(path).max(), np.abs(m0).max(), np.abs(m1).max())
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("$x$, а.о.")
    ax.set_ylabel("$y$, а.о.")
    ax.legend(loc="upper right")
    return ax


# ---------------------------------------------------------------------------
# Porkchop-type contour plots
# ---------------------------------------------------------------------------


def plot_porkchop(
    ax,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    levels,
    colorbar_label: str,
    line_levels=None,
    label_digits: int = 1,
    mark_min: bool = True,
    min_label: str | None = None,
):
    """Filled contours of z(y, x) on the single-hue ramp, labelled lines, minimum marker.

    Args:
        x, y: 1-D grid coordinates (output units), z: array of shape (len(y), len(x)).
            NaN cells (degenerate solutions) are left blank.
        levels: filled-contour levels; values above the last one share its colour.
        line_levels: levels of the labelled lines (default: every other level).
    Returns the filled-contour set (for a shared colour bar, if needed).
    """
    z = np.asarray(z, dtype=float)
    cf = ax.contourf(x, y, z, levels=levels, cmap=SEQUENTIAL, extend="max")
    line_levels = levels[::2] if line_levels is None else line_levels
    cs = ax.contour(x, y, z, levels=line_levels, colors="white", linewidths=0.6)
    labels = ax.clabel(cs, fmt=lambda v: comma(v, label_digits), fontsize=7, colors=INK)
    for text in labels:  # white halo keeps dark labels readable on the dark end of the ramp
        text.set_path_effects([patheffects.withStroke(linewidth=2.2, foreground="white")])
    cbar = ax.figure.colorbar(cf, ax=ax, pad=0.02)
    cbar.set_label(colorbar_label)
    cbar.outline.set_linewidth(0.4)
    ax.grid(False)

    if mark_min and np.isfinite(z).any():
        i, j = np.unravel_index(np.nanargmin(z), z.shape)
        ax.plot(x[j], y[i], "o", ms=7, mfc=INK, mec="white", mew=1.0, zorder=5)
        text = min_label or f"min {comma(z[i, j], 2)}"
        ax.annotate(text, (x[j], y[i]), xytext=(7, 5), textcoords="offset points", color=INK)
    return cf
