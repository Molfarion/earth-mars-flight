"""Result containers and output: text logs, LaTeX tables, cache of heavy grids.

Units inside the package: km, s, km/s; times are seconds past J2000 (TDB).
Conversion to days, degrees and calendar dates happens only here, on output.

Numbers in LaTeX tables use the decimal comma ("5{,}691") and a thin space
between thousands ("924\\,649"), as Ukrainian typesetting requires.
"""

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from marsflight.constants import DAY
from marsflight.timeutil import datetime_from_t

# ---------------------------------------------------------------------------
# Output locations (all generated, ignored by git)
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]  # repository root (src layout)
RESULTS_DIR = ROOT / "results"  # text logs
CACHE_DIR = RESULTS_DIR / "cache"  # .npz of heavy computations
IMAGES_DIR = ROOT / "docs" / "images"  # PDF plots for the report
TABLES_DIR = ROOT / "docs" / "tables"  # .tex fragments for \input{}


# ---------------------------------------------------------------------------
# Transfer solution
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TransferSolution:
    """Two-impulse Earth -> Mars transfer in the patched-conic approximation.

    Heliocentric states of the spacecraft at departure (r1, v1) and arrival
    (r2, v2); v_inf_* are the hyperbolic excess velocity vectors relative to
    Earth and Mars; dv_* are the planetocentric impulses.
    """

    model: str
    t0: float  # departure, s past J2000
    dt: float  # time of flight, s
    r1: np.ndarray
    v1: np.ndarray
    r2: np.ndarray
    v2: np.ndarray
    v_inf_dep: np.ndarray
    v_inf_arr: np.ndarray
    dv_dep: float  # km/s
    dv_arr: float  # km/s

    @property
    def t_arr(self) -> float:
        """Arrival time, s past J2000."""
        return self.t0 + self.dt

    @property
    def c3(self) -> float:
        """Characteristic energy C3 = |v_inf_dep|^2, km^2/s^2."""
        return float(self.v_inf_dep @ self.v_inf_dep)

    @property
    def dv_total(self) -> float:
        """Total impulse, km/s."""
        return self.dv_dep + self.dv_arr


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

_LATEX_SPECIAL = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def latex_escape(text: str) -> str:
    """Escape LaTeX special characters in plain text (not for cells with formulas)."""
    return "".join(_LATEX_SPECIAL.get(ch, ch) for ch in text)


def fmt(x, digits: int = 3, latex: bool = True) -> str:
    """Format a number with a fixed number of decimals.

    latex=True: decimal comma "{,}", thin-space thousands "\\,", minus "$-$",
    NaN -> "---". latex=False: plain text with a decimal comma and "-" / "nan".
    """
    if x is None or not np.isfinite(x):
        return "---" if latex else "nan"
    s = f"{abs(float(x)):,.{digits}f}"  # "924,649.000"
    int_part, _, frac = s.partition(".")
    if latex:
        out = int_part.replace(",", r"\,") + ("{,}" + frac if frac else "")
        minus = "$-$"
    else:
        out = int_part.replace(",", " ") + ("," + frac if frac else "")
        minus = "-"
    # no "-0,000" after rounding
    return (minus + out) if x < 0 and float(s.replace(",", "")) != 0 else out


def fmt_date(t: float, with_time: bool = False) -> str:
    """Calendar date of t (s past J2000) as 15.11.2026 [23:32]."""
    d = datetime_from_t(t)
    return d.strftime("%d.%m.%Y %H:%M" if with_time else "%d.%m.%Y")


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------


def _prepare(out_dir: Path | None, default: Path, filename: str) -> Path:
    directory = Path(out_dir) if out_dir is not None else default
    directory.mkdir(parents=True, exist_ok=True)
    return directory / filename


def write_text(name: str, text: str, out_dir: Path | None = None) -> Path:
    """Write a text log to <out_dir or results/>/<name>.txt (UTF-8); return its path."""
    path = _prepare(out_dir, RESULTS_DIR, f"{name}.txt")
    path.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")
    return path


def latex_table(
    rows: Sequence[Sequence[str]],
    header: Sequence[str],
    caption: str,
    label: str,
    align: str | None = None,
) -> str:
    """Source of a booktabs table (caption above, as in Ukrainian standards).

    Cells, header and caption are inserted as is (they may contain LaTeX);
    use latex_escape() for plain text with special characters.
    """
    ncol = len(header)
    for k, row in enumerate(rows):
        if len(row) != ncol:
            raise ValueError(f"row {k} has {len(row)} cells, header has {ncol}")
    align = align or "l" + "c" * (ncol - 1)
    if len(align) != ncol:
        raise ValueError(f"align {align!r} does not match {ncol} columns")

    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        rf"  \caption{{{caption}}}",
        rf"  \label{{{label}}}",
        rf"  \begin{{tabular}}{{{align}}}",
        r"    \toprule",
        "    " + " & ".join(header) + r" \\",
        r"    \midrule",
        *("    " + " & ".join(row) + r" \\" for row in rows),
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def to_latex_table(
    rows: Sequence[Sequence[str]],
    header: Sequence[str],
    caption: str,
    label: str,
    name: str,
    out_dir: Path | None = None,
    align: str | None = None,
) -> Path:
    """Write latex_table(...) to <out_dir or docs/tables/>/<name>.tex; return its path."""
    path = _prepare(out_dir, TABLES_DIR, f"{name}.tex")
    path.write_text(latex_table(rows, header, caption, label, align), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Tables of transfer solutions (rows = quantities, columns = models)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Quantity:
    """A row of the solution table: how to get, label and format a value."""

    tex: str  # label in LaTeX
    text: str  # label in the text log
    unit_tex: str
    unit_text: str
    get: Callable[[TransferSolution], object]
    digits: int | None = 3  # None: the value is already a string (dates)


SOLUTION_QUANTITIES: tuple[Quantity, ...] = (
    Quantity("Дата старту", "Дата старту", "", "", lambda s: fmt_date(s.t0), None),
    Quantity("Дата прибуття", "Дата прибуття", "", "", lambda s: fmt_date(s.t_arr), None),
    Quantity(r"Тривалість $\Delta t$", "Тривалість", "доби", "доби", lambda s: s.dt / DAY, 1),
    # no "²" in the text unit: the Windows console (cp1251) cannot print it
    Quantity("$C_3$", "C3", r"км$^2$/с$^2$", "км^2/с^2", lambda s: s.c3, 3),
    Quantity(
        r"$v_{\infty,\mathrm{d}}$",
        "v_inf відльоту",
        "км/с",
        "км/с",
        lambda s: np.linalg.norm(s.v_inf_dep),
    ),
    Quantity(
        r"$v_{\infty,\mathrm{a}}$",
        "v_inf прибуття",
        "км/с",
        "км/с",
        lambda s: np.linalg.norm(s.v_inf_arr),
    ),
    Quantity(r"$\Delta v_\mathrm{dep}$", "dv відльоту", "км/с", "км/с", lambda s: s.dv_dep),
    Quantity(r"$\Delta v_\mathrm{arr}$", "dv гальмування", "км/с", "км/с", lambda s: s.dv_arr),
    Quantity(r"$\Delta v_\Sigma$", "dv сумарне", "км/с", "км/с", lambda s: s.dv_total),
)


def _value(q: Quantity, sol: TransferSolution, latex: bool) -> str:
    v = q.get(sol)
    return str(v) if q.digits is None else fmt(v, q.digits, latex=latex)


def solution_rows(
    solutions: Sequence[TransferSolution],
    quantities: Sequence[Quantity] = SOLUTION_QUANTITIES,
) -> list[list[str]]:
    """LaTeX rows [label, unit, value per solution]."""
    return [[q.tex, q.unit_tex, *(_value(q, s, True) for s in solutions)] for q in quantities]


def solution_table(
    solutions: Sequence[TransferSolution],
    caption: str,
    label: str,
    name: str,
    out_dir: Path | None = None,
    extra_rows: Sequence[Sequence[str]] = (),
) -> Path:
    """Write the comparison table of solutions (one column per model) to .tex."""
    header = ["Величина", "Од.", *(s.model for s in solutions)]
    rows = solution_rows(solutions) + [list(r) for r in extra_rows]
    return to_latex_table(rows, header, caption, label, name, out_dir)


def solution_text(
    sol: TransferSolution,
    quantities: Sequence[Quantity] = SOLUTION_QUANTITIES,
    extra: Sequence[tuple[str, str]] = (),
) -> str:
    """Plain-text block with the solution parameters, for logs.

    ``extra``: additional (label, value with unit) lines, aligned with the rest.
    """
    items = [
        (q.text, _value(q, sol, False) + (f" {q.unit_text}" if q.unit_text else ""))
        for q in quantities
    ] + list(extra)
    width = max(len(label) for label, _ in items)
    return "\n".join([f"Модель {sol.model}"] + [f"  {lab:<{width}} : {val}" for lab, val in items])


# ---------------------------------------------------------------------------
# Cache of heavy computations (porkchop grids, Monte Carlo)
# ---------------------------------------------------------------------------


def cached(
    name: str,
    compute: Callable[[], Mapping[str, np.ndarray]],
    params: Mapping[str, object],
    out_dir: Path | None = None,
    refresh: bool = False,
) -> dict[str, np.ndarray]:
    """Return compute() from results/cache/<name>-<hash(params)>.npz, computing it if needed.

    ``params`` must contain everything the result depends on (grid limits, model
    options): a different set gives a different file. Values must be JSON-serialisable.
    """
    key = hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()[:12]
    path = _prepare(out_dir, CACHE_DIR, f"{name}-{key}.npz")
    if path.exists() and not refresh:
        with np.load(path) as data:
            return {k: data[k] for k in data.files}
    result = {k: np.asarray(v) for k, v in compute().items()}
    np.savez_compressed(path, **result)
    return result
