import importlib.util
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load_script(name: str):
    """Import scripts/<name>.py as a module (scripts are not a package)."""
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_package_imports():
    import marsflight  # noqa: F401


def test_task2_baseline_quick(tmp_path, capsys):
    paths = load_script("task2_baseline").main(quick=True, out=tmp_path)

    figures = {"v1_trajectory", "v1_porkchop", "v3_trajectory", "v3_porkchop"}
    assert set(paths) == figures | {"table", "log"}
    for path in paths.values():
        assert path.parent == tmp_path
        assert path.stat().st_size > 0
    for key in figures:
        assert paths[key].read_bytes().startswith(b"%PDF")

    table = paths["table"].read_text(encoding="utf-8")
    assert r"\label{tab:task2-baseline}" in table
    assert "& V1 & V2 & V3" in table
    assert "15.11.2026" in table and "5{,}691" in table  # V1
    assert "5{,}686" in table  # V2
    assert "31.10.2026" in table and "5{,}678" in table  # V3

    log = paths["log"].read_text(encoding="utf-8")
    assert "5,691 км/с" in log and "5,686 км/с" in log and "5,678 км/с" in log
    assert "тип II" in log
    log.encode("cp1251")  # printable in the Windows console

    # the grids were cached inside --out, not in the repository
    assert len(list((tmp_path / "cache").glob("v1_porkchop-*.npz"))) == 1
    assert len(list((tmp_path / "cache").glob("v3_porkchop-*.npz"))) == 1
    assert "-> " in capsys.readouterr().out


def test_task2_baseline_quick_uses_cache(tmp_path, monkeypatch):
    module = load_script("task2_baseline")
    module.main(quick=True, out=tmp_path)

    def fail(*args, **kwargs):
        pytest.fail("grid recomputed although it is cached")

    monkeypatch.setattr(module.V1AnalyticModel, "grid", fail)
    monkeypatch.setattr(module.V3PatchedModel, "grid", fail)
    module.main(quick=True, out=tmp_path)
