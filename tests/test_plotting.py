import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.ticker import FuncFormatter

from marsflight import plotting, results
from marsflight.constants import AU, DAY, DEG
from marsflight.models.v1_analytic import V1AnalyticModel
from marsflight.plotting import (
    COLORS,
    CommaFormatter,
    comma,
    plot_porkchop,
    plot_transfer_2d,
    save,
    setup_style,
)


@pytest.fixture(autouse=True)
def style():
    with mpl.rc_context():
        setup_style()
        yield
    plt.close("all")


@pytest.fixture(scope="module")
def model():
    return V1AnalyticModel()


def test_setup_style_fonts_and_embedding():
    assert mpl.rcParams["font.serif"][0] == "DejaVu Serif"
    assert mpl.rcParams["pdf.fonttype"] == 42
    assert tuple(mpl.rcParams["figure.figsize"]) == plotting.FULL


def test_comma():
    assert comma(5.6914, 2) == "5,69"
    assert comma(-1.25, 1) == "−1,2"  # true minus sign
    assert comma(14, 1) == "14,0"


def test_comma_formatter():
    fig, ax = plt.subplots()
    ax.plot([0, 1.5], [0, 2.5])
    ax.xaxis.set_major_formatter(CommaFormatter())
    fig.canvas.draw()
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert any("," in s for s in labels)
    assert not any("." in s for s in labels)


def test_save_writes_pdf_and_closes(tmp_path):
    fig, ax = plt.subplots()
    ax.plot([0, 0.5, 1.0], [1.5, 2.5, 3.5])
    path = save(fig, "simple", tmp_path)
    assert path == tmp_path / "simple.pdf"
    assert path.read_bytes().startswith(b"%PDF")
    assert not plt.fignum_exists(fig.number)


def test_save_uses_comma_but_keeps_custom_formatters(tmp_path):
    fig, ax = plt.subplots()
    ax.plot([0, 0.5], [0, 0.5])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: "a"))
    save(fig, "fmt", tmp_path)
    assert isinstance(ax.xaxis.get_major_formatter(), CommaFormatter)
    assert isinstance(ax.yaxis.get_major_formatter(), FuncFormatter)


def test_save_default_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(results, "IMAGES_DIR", tmp_path / "images")
    fig, _ = plt.subplots()
    assert save(fig, "x") == tmp_path / "images" / "x.pdf"


def test_plot_transfer_2d(tmp_path, model):
    sol = model.baseline()
    fig, ax = plt.subplots(figsize=plotting.SQUARE)
    plot_transfer_2d(ax, model, sol, n_points=50)
    # trajectory line starts at Earth and ends at Mars (AU)
    sc = next(line for line in ax.get_lines() if line.get_label() == "КА")
    xy = np.column_stack(sc.get_data())
    np.testing.assert_allclose(xy[0], sol.r1[:2] / AU, atol=1e-9)
    np.testing.assert_allclose(xy[-1], sol.r2[:2] / AU, atol=1e-6)
    labels = {t.get_text() for t in ax.get_legend().get_texts()}
    assert labels == {"КА", "Земля", "Марс"}
    colors = {line.get_label(): line.get_color() for line in ax.get_lines()}
    assert colors["Земля"] == COLORS["earth"] and colors["Марс"] == COLORS["mars"]
    assert ax.get_aspect() == 1.0
    assert save(fig, "transfer", tmp_path).stat().st_size > 1000


def test_plot_porkchop(tmp_path, model):
    phi = np.linspace(20, 70, 9)
    dt = np.linspace(200, 320, 7)
    g = model.grid(phi * DEG, dt * DAY)
    fig, ax = plt.subplots()
    cf = plot_porkchop(ax, phi, dt, g["dv_total"], np.arange(5.5, 9.01, 0.5), "dv")
    assert len(cf.levels) == 8
    # minimum marker at the grid minimum
    i, j = np.unravel_index(np.nanargmin(g["dv_total"]), g["dv_total"].shape)
    marker = ax.get_lines()[-1]
    assert marker.get_xdata()[0] == phi[j] and marker.get_ydata()[0] == dt[i]
    assert len(fig.axes) == 2  # plot + colour bar
    assert save(fig, "porkchop", tmp_path).stat().st_size > 1000


def test_plot_porkchop_with_nan_cells(tmp_path):
    x, y = np.arange(5.0), np.arange(4.0)
    z = np.add.outer(y, x)
    z[1, 2] = np.nan
    fig, ax = plt.subplots()
    plot_porkchop(ax, x, y, z, [0, 2, 4, 6], "z", min_label="мін.")
    assert any(t.get_text() == "мін." for t in ax.texts)
    save(fig, "nan", tmp_path)
