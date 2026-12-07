import importlib.util
import json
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


def test_task1_phase_window_quick(tmp_path):
    paths = load_script("task1_phase_window").main(quick=True, out=tmp_path)

    figures = {"phase_dv", "miss_distance", "tangent_frames"}
    assert set(paths) == figures | {"table", "log"}
    for key in figures:
        assert paths[key].parent == tmp_path
        assert paths[key].read_bytes().startswith(b"%PDF")

    table = paths["table"].read_text(encoding="utf-8")
    assert r"\label{tab:task1-phase-window}" in table
    assert "6{,}0 & 31{,}" in table  # V1: 6 km/s from ~31.7 deg
    assert "13.11.2026--19.11.2026" in table  # V2: SOI reached without correction

    log = paths["log"].read_text(encoding="utf-8")
    assert "779,9 діб" in log and "15.11.2026" in log
    log.encode("cp1251")
    for name in ("v1_phase_profile", "v2_miss_distance", "v2_retarget", "v3_porkchop"):
        assert len(list((tmp_path / "cache").glob(f"{name}-*.npz"))) == 1


def test_task3_launch_date_quick(tmp_path):
    paths = load_script("task3_launch_date").main(quick=True, out=tmp_path)
    assert set(paths) == {"launch_date", "table", "log"}
    assert paths["launch_date"].read_bytes().startswith(b"%PDF")

    table = paths["table"].read_text(encoding="utf-8")
    assert r"\label{tab:task3-launch-date}" in table
    assert "31.10.2026 & 0 & 311 & 5{,}678" in table  # the V3 optimum
    assert "& $-$30 &" in table and "& +30 &" in table

    log = paths["log"].read_text(encoding="utf-8")
    assert "15.11.2026" in log and "31.10.2026" in log
    log.encode("cp1251")
    for name in ("v1_launch_date", "v3_launch_date"):
        assert len(list((tmp_path / "cache").glob(f"{name}-*.npz"))) == 1


def test_task6_time_vs_cost_quick(tmp_path):
    paths = load_script("task6_time_vs_cost").main(quick=True, out=tmp_path)
    assert set(paths) == {"time_vs_cost", "table", "log"}
    assert paths["time_vs_cost"].read_bytes().startswith(b"%PDF")

    table = paths["table"].read_text(encoding="utf-8")
    assert r"\label{tab:task6-time-vs-cost}" in table
    assert "180 & 6{,}7" in table  # V1 Lambert optimum at 180 days (MODEL-V1 §6.4: 6,72)
    assert "nan" not in table

    log = paths["log"].read_text(encoding="utf-8")
    assert "найдешевший переліт" in log
    log.encode("cp1251")
    for name in ("v1_pareto", "v3_pareto", "v3_porkchop"):
        assert len(list((tmp_path / "cache").glob(f"{name}-*.npz"))) == 1


def test_task5_scenarios(tmp_path):
    module = load_script("task5_scenarios")
    assert [module.days(n * 86400.0) for n in (1, 11, 21, 272, 311, 763, 112)] == [
        "1 доба",
        "11 діб",
        "21 доба",
        "272 доби",
        "311 діб",
        "763 доби",
        "112 діб",
    ]
    paths = module.main(out=tmp_path)
    assert set(paths) == {"dv", "orbits", "table", "log"}
    for key in ("dv", "orbits"):
        assert paths[key].read_bytes().startswith(b"%PDF")

    table = paths["table"].read_text(encoding="utf-8")
    assert r"\label{tab:task5-scenarios}" in table
    assert "& V3 & 31.10.2026 & 311 & 3{,}636 & 2{,}043 & 5{,}678 & --- \\" in table  # baseline
    assert "& V1 & --- & 763 &" in table  # bi-elliptic, MODEL-V1 §8: 763 days
    assert "0{,}000 & 3{,}632 & $-$2{,}047" in table  # flyby: no braking

    log = paths["log"].read_text(encoding="utf-8")
    assert "8,58 км/с" in log  # bi-elliptic heliocentric sum, MODEL-V1 §8: 8,6
    log.encode("cp1251")


def test_export_viewer(tmp_path):
    paths = load_script("export_viewer").main(out=tmp_path)
    scene = json.loads(paths["scene"].read_text(encoding="utf-8"))
    ids = [t["id"] for t in scene["trajectories"]]
    assert ids == ["v1-baseline", "v2-baseline", "v3-baseline", "v3-type1", "v3-fast"]
    assert {t["eph"] for t in scene["trajectories"]} == {"circular", "standish"}
