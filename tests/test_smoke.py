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

    assert set(paths) == {"trajectory", "porkchop", "table", "log"}
    for path in paths.values():
        assert path.parent == tmp_path
        assert path.stat().st_size > 0
    assert paths["trajectory"].read_bytes().startswith(b"%PDF")
    assert paths["porkchop"].read_bytes().startswith(b"%PDF")

    table = paths["table"].read_text(encoding="utf-8")
    assert r"\label{tab:task2-baseline}" in table
    assert "15.11.2026" in table and "5{,}691" in table

    log = paths["log"].read_text(encoding="utf-8")
    assert "5,691 км/с" in log
    log.encode("cp1251")  # printable in the Windows console

    # the grid was cached inside --out, not in the repository
    assert len(list((tmp_path / "cache").glob("v1_porkchop-*.npz"))) == 1
    assert "-> " in capsys.readouterr().out


def test_task2_baseline_quick_uses_cache(tmp_path, monkeypatch):
    module = load_script("task2_baseline")
    module.main(quick=True, out=tmp_path)

    def fail(*args, **kwargs):
        pytest.fail("grid recomputed although it is cached")

    monkeypatch.setattr(module.V1AnalyticModel, "grid", fail)
    module.main(quick=True, out=tmp_path)
