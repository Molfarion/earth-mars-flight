import copy
import json
from datetime import datetime

import numpy as np
import pytest

from marsflight import viewer_export as ve
from marsflight.constants import AU, DAY, MU_SUN
from marsflight.ephemeris.circular import CircularEphemeris
from marsflight.ephemeris.standish import StandishEphemeris
from marsflight.kepler import propagate_kepler
from marsflight.models.v1_analytic import V1AnalyticModel
from marsflight.timeutil import t_from_datetime

EPOCH0 = datetime(2026, 8, 1)
T_END = datetime(2027, 10, 1)


@pytest.fixture(scope="module")
def scene():
    t0 = t_from_datetime(EPOCH0)
    times = t0 + np.arange(0, 400) * DAY
    ephs = {
        "circular": {
            "label": "кола",
            "bodies": [ve.body_entry(CircularEphemeris(), b, t0, times) for b in ("earth", "mars")],
        },
        "standish": {
            "label": "Standish",
            "bodies": [ve.body_entry(StandishEphemeris(), b, t0, times) for b in ("earth", "mars")],
        },
    }
    sol = V1AnalyticModel().baseline()
    taus = np.linspace(0, sol.dt, 50)
    st = [propagate_kepler(sol.r1, sol.v1, tau, MU_SUN) for tau in taus]
    tr = ve.trajectory_entry(
        "v1",
        "V1",
        "Гоман",
        "circular",
        t0,
        sol.t0 + taus,
        np.array([s[0] for s in st]),
        np.array([s[1] for s in st]),
        [(sol.t0, "старт"), (sol.t_arr, "прибуття")],
        {"Δv": "5,691 км/с"},
    )
    return ve.build_scene(EPOCH0, T_END, ephs, [tr])


def test_units_and_meta(scene):
    m = scene["meta"]
    assert m["epoch0"] == "2026-08-01T00:00:00"
    assert m["units"]["length"] == "AU" and m["units"]["time"] == "day"
    assert m["t_end"] == pytest.approx(426.0)


def test_body_track_in_au_and_days(scene):
    earth = scene["ephemerides"]["standish"]["bodies"][0]
    assert earth["t"][0] == 0.0 and earth["t"][1] == pytest.approx(1.0)
    r = np.linalg.norm(earth["xyz"], axis=1)
    assert 0.98 < r.min() and r.max() < 1.02
    ref, _ = StandishEphemeris().state("earth", t_from_datetime(EPOCH0) + 100 * DAY)
    np.testing.assert_allclose(earth["xyz"][100], ref / AU, atol=1e-7)


def test_orbit_is_closed(scene):
    for eph in scene["ephemerides"].values():
        for body in eph["bodies"]:
            orbit = np.array(body["orbit"])
            assert np.linalg.norm(orbit[0] - orbit[-1]) < 2e-3  # one period (Standish: osculating)


def test_trajectory_ends_at_mars_of_its_ephemeris(scene):
    tr = scene["trajectories"][0]
    mars = scene["ephemerides"]["circular"]["bodies"][1]
    t_arr = tr["t"][-1]
    m = [np.interp(t_arr, mars["t"], np.array(mars["xyz"])[:, k]) for k in range(3)]
    # linear interpolation of a daily track: ~1e-4 AU chord error
    assert np.linalg.norm(np.array(tr["xyz"][-1]) - m) < 2e-4
    assert tr["speed"][0] == pytest.approx(32.73, abs=0.01)  # Hohmann perihelion speed, km/s
    assert tr["events"][-1]["t"] == pytest.approx(t_arr)


def test_json_roundtrip(scene, tmp_path):
    path = ve.write_scene(scene, tmp_path / "data" / "scene.json")
    back = json.loads(path.read_text(encoding="utf-8"))
    assert back == json.loads(json.dumps(scene))
    assert "Гоман" in path.read_text(encoding="utf-8")  # not \u-escaped


def _broken(scene, edit):
    bad = copy.deepcopy(scene)
    edit(bad)
    return bad


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda s: s.pop("context"), "missing context"),
        (lambda s: s["meta"].update(schema=99), "schema"),
        (lambda s: s["meta"]["units"].update(length="km"), "units"),
        (lambda s: s["ephemerides"]["circular"]["bodies"].pop(), "earth and mars"),
        (lambda s: s["trajectories"][0].update(eph="de440"), "unknown ephemeris"),
        (lambda s: s["trajectories"].append(copy.deepcopy(s["trajectories"][0])), "unique"),
        (lambda s: s["trajectories"][0]["t"].reverse(), "not increasing"),
        (lambda s: s["trajectories"][0]["speed"].pop(), "lengths differ"),
        (lambda s: s["trajectories"][0]["xyz"][3].pop(), "finite"),
        (lambda s: s["trajectories"][0]["xyz"][3].__setitem__(0, float("nan")), "finite"),
        (lambda s: s["trajectories"][0]["events"].append({"t": -5.0, "name": "x"}), "outside"),
        (lambda s: s["ephemerides"]["standish"]["bodies"][0].pop("orbit"), "missing orbit"),
    ],
)
def test_validation_catches(scene, edit, message):
    with pytest.raises(ValueError, match=message):
        ve.validate_scene(_broken(scene, edit))
    with pytest.raises(ValueError, match=message):
        ve.write_scene(_broken(scene, edit), "unused.json")


def test_orbital_period():
    r, v = CircularEphemeris().state("mars", 0.0)
    assert ve.orbital_period(r, v) / DAY == pytest.approx(687.0, abs=0.1)
