import numpy as np
import pytest

from marsflight import results
from marsflight.constants import DAY
from marsflight.models.v1_analytic import V1AnalyticModel
from marsflight.results import (
    SOLUTION_QUANTITIES,
    cached,
    fmt,
    fmt_date,
    latex_escape,
    latex_table,
    solution_rows,
    solution_table,
    solution_text,
    to_latex_table,
    write_text,
)
from marsflight.timeutil import t_from_datetime


@pytest.fixture(scope="module")
def baseline():
    return V1AnalyticModel().baseline()


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "x, digits, tex, text",
    [
        (5.6914, 3, "5{,}691", "5,691"),
        (5.6916, 3, "5{,}692", "5,692"),  # rounds up
        (258.87, 1, "258{,}9", "258,9"),
        (924_649.2, 0, r"924\,649", "924 649"),
        (1_234_567.891, 2, r"1\,234\,567{,}89", "1 234 567,89"),
        (-12.5, 1, "$-$12{,}5", "-12,5"),
        (-0.0001, 3, "0{,}000", "0,000"),  # no "-0"
        (0.0, 2, "0{,}00", "0,00"),
        (7, 0, "7", "7"),
        (np.float64(2.5), 1, "2{,}5", "2,5"),
    ],
)
def test_fmt(x, digits, tex, text):
    assert fmt(x, digits) == tex
    assert fmt(x, digits, latex=False) == text


@pytest.mark.parametrize("x", [np.nan, np.inf, None])
def test_fmt_not_finite(x):
    assert fmt(x) == "---"
    assert fmt(x, latex=False) == "nan"


def test_fmt_date():
    from datetime import datetime

    t = t_from_datetime(datetime(2026, 11, 15, 23, 32, 24))
    assert fmt_date(t) == "15.11.2026"
    assert fmt_date(t, with_time=True) == "15.11.2026 23:32"


def test_latex_escape():
    assert latex_escape("50% of a_b & c#1 $x") == r"50\% of a\_b \& c\#1 \$x"
    assert latex_escape(r"\{~^}") == r"\textbackslash{}\{\textasciitilde{}\textasciicircum{}\}"
    assert latex_escape("Дата старту") == "Дата старту"


# ---------------------------------------------------------------------------
# LaTeX tables
# ---------------------------------------------------------------------------


def test_latex_table_structure():
    src = latex_table([["a", "1"], ["b", "2"]], ["Name", "Value"], "Caption", "tab:x")
    lines = src.splitlines()
    assert lines[0] == r"\begin{table}[htbp]"
    assert lines[-1] == r"\end{table}"
    assert r"\caption{Caption}" in src and r"\label{tab:x}" in src
    assert r"\begin{tabular}{lc}" in src
    # caption above the tabular, rules in the right order
    order = [src.index(s) for s in (r"\caption", r"\toprule", r"\midrule", r"\bottomrule")]
    assert order == sorted(order)
    assert r"    a & 1 \\" in lines
    assert src.count(r"\\") == 3  # header + 2 rows


def test_latex_table_custom_align():
    assert r"\begin{tabular}{rr}" in latex_table([["1", "2"]], ["A", "B"], "c", "l", align="rr")


def test_latex_table_rejects_bad_rows():
    with pytest.raises(ValueError, match="row 1"):
        latex_table([["a", "1"], ["b"]], ["Name", "Value"], "c", "l")
    with pytest.raises(ValueError, match="align"):
        latex_table([["a", "1"]], ["Name", "Value"], "c", "l", align="lcc")


def test_to_latex_table_writes_utf8(tmp_path):
    path = to_latex_table([["Дата", "1"]], ["Величина", "V1"], "Підпис", "tab:y", "t", tmp_path)
    assert path == tmp_path / "t.tex"
    text = path.read_text(encoding="utf-8")
    assert "Величина" in text and "Підпис" in text


def test_writers_create_missing_directory(tmp_path):
    out = tmp_path / "a" / "b"
    assert write_text("log", "x", out).exists()
    assert to_latex_table([["1"]], ["A"], "c", "l", "t", out).exists()


def test_write_text(tmp_path):
    path = write_text("log", "рядок 1\nрядок 2", tmp_path)
    assert path == tmp_path / "log.txt"
    assert path.read_text(encoding="utf-8") == "рядок 1\nрядок 2\n"


def test_default_directories_inside_repo():
    assert (results.ROOT / "pyproject.toml").exists()
    assert results.IMAGES_DIR == results.ROOT / "docs" / "images"
    assert results.TABLES_DIR == results.ROOT / "docs" / "tables"
    assert results.CACHE_DIR.parent == results.RESULTS_DIR


def test_default_directory_used(tmp_path, monkeypatch):
    monkeypatch.setattr(results, "RESULTS_DIR", tmp_path)
    assert write_text("log", "x") == tmp_path / "log.txt"


# ---------------------------------------------------------------------------
# Solution tables
# ---------------------------------------------------------------------------


def test_solution_rows(baseline):
    rows = solution_rows([baseline, baseline])
    assert len(rows) == len(SOLUTION_QUANTITIES)
    assert all(len(r) == 4 for r in rows)
    values = {r[0]: r[2] for r in rows}
    assert values["Дата старту"] == "15.11.2026"
    assert values["Дата прибуття"] == "01.08.2027"
    assert values[r"Тривалість $\Delta t$"] == "258{,}9"
    assert values["$C_3$"] == "8{,}672"
    assert values[r"$\Delta v_\Sigma$"] == "5{,}691"


def test_solution_rows_values_follow_solution(baseline):
    """Values come from the solution, converted to output units."""
    rows = {r[0]: r[2] for r in solution_rows([baseline])}
    assert rows[r"Тривалість $\Delta t$"] == fmt(baseline.dt / DAY, 1)
    assert rows[r"$\Delta v_\mathrm{dep}$"] == fmt(baseline.dv_dep)


def test_solution_table(tmp_path, baseline):
    path = solution_table(
        [baseline],
        "Базова траєкторія",
        "tab:v1",
        "v1_baseline",
        tmp_path,
        extra_rows=[[r"$\varphi_0$", r"$^\circ$", "44{,}3"]],
    )
    text = path.read_text(encoding="utf-8")
    assert r"Величина & Од. & V1 \\" in text
    assert r"\varphi_0" in text
    assert text.count(r"\\") == 1 + len(SOLUTION_QUANTITIES) + 1


def test_solution_text(baseline):
    text = solution_text(baseline)
    assert text.splitlines()[0] == "Модель V1"
    assert "5,691 км/с" in text
    assert "15.11.2026" in text
    # printable in the Windows console
    text.encode("cp1251")


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------


def test_cached_computes_once(tmp_path):
    calls = []

    def compute():
        calls.append(1)
        return {"a": np.arange(3), "b": np.eye(2)}

    first = cached("grid", compute, {"n": 3}, tmp_path)
    second = cached("grid", compute, {"n": 3}, tmp_path)
    assert len(calls) == 1
    np.testing.assert_array_equal(first["a"], second["a"])
    np.testing.assert_array_equal(second["b"], np.eye(2))
    assert len(list(tmp_path.glob("grid-*.npz"))) == 1


def test_cached_depends_on_params_and_refresh(tmp_path):
    calls = []

    def compute():
        calls.append(1)
        return {"a": np.array([len(calls)])}

    cached("grid", compute, {"n": 3}, tmp_path)
    cached("grid", compute, {"n": 4}, tmp_path)
    cached("grid", compute, {"n": 4}, tmp_path)
    assert len(calls) == 2
    fresh = cached("grid", compute, {"n": 4}, tmp_path, refresh=True)
    assert len(calls) == 3 and fresh["a"][0] == 3
