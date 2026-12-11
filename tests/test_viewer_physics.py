"""The planner's JavaScript physics (viewer/src/physics.js) against the Python package."""

import json
import shutil
import subprocess
from datetime import datetime

import numpy as np
import pytest

from marsflight.conics import impact_parameter
from marsflight.constants import DAY, MU_SUN
from marsflight.ephemeris.standish import StandishEphemeris
from marsflight.kepler import propagate_kepler
from marsflight.lambert import transfer_angle
from marsflight.models.v3_patched import V3PatchedModel
from marsflight.results import ROOT
from marsflight.timeutil import t_from_datetime

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")

J2000 = 2_451_545.0


def run_js(body: str, data) -> object:
    """Run the body of a JS function of (physics, data) in Node; return its result."""
    url = (ROOT / "viewer" / "src" / "physics.js").as_uri()
    script = (
        f"import * as physics from {json.dumps(url)};\n"
        f"const data = {json.dumps(data)};\n"
        f"const main = () => {{ {body} }};\n"
        "console.log(JSON.stringify(main()));\n"
    )
    out = subprocess.run(
        [NODE, "--input-type=module", "-"],
        input=script,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(out.stdout)


def random_transfers(n: int):
    """Times (s past J2000) and times of flight (s) away from the 180 deg ridge."""
    rng = np.random.default_rng(7)
    eph = StandishEphemeris()
    rows = []
    while len(rows) < n:
        t0 = t_from_datetime(datetime(2024, 1, 1)) + rng.uniform(0, 23 * 365) * DAY
        dt = rng.uniform(110, 440) * DAY
        theta = transfer_angle(eph.state("earth", t0)[0], eph.state("mars", t0 + dt)[0])
        if abs(np.sin(theta)) > 0.02:
            rows.append((t0, dt))
    return rows


@pytest.mark.parametrize("body", ["earth", "mars"])
def test_ephemeris(body):
    eph = StandishEphemeris()
    days = np.linspace(0, 18_000, 40)
    js = run_js(
        f"return data.map((jd) => [physics.position('{body}', jd), "
        f"physics.velocity('{body}', jd)]);",
        (J2000 + days).tolist(),
    )
    r, v = eph.state(body, days * DAY)
    np.testing.assert_allclose([row[0] for row in js], r, atol=1.0)  # km
    np.testing.assert_allclose([row[1] for row in js], v, atol=1e-5)  # km/s


def test_transfers():
    model = V3PatchedModel()
    rows = random_transfers(60)
    js = run_js(
        "return data.map(([jd, days]) => physics.transfer(jd, days));",
        [(J2000 + t0 / DAY, dt / DAY) for t0, dt in rows],
    )
    for (t0, dt), got in zip(rows, js, strict=True):
        sol = model.solve(t0, dt)
        assert got["dvDep"] == pytest.approx(sol.dv_dep, rel=1e-5, abs=1e-4)
        assert got["dvArr"] == pytest.approx(sol.dv_arr, rel=1e-5, abs=1e-4)
        np.testing.assert_allclose(got["v1"], sol.v1, atol=1e-4)
        np.testing.assert_allclose(got["vInfDep"], sol.v_inf_dep, atol=1e-4)
        np.testing.assert_allclose(got["vInfArr"], sol.v_inf_arr, atol=1e-4)


def test_hyperbola_of_the_close_ups():
    """Against Python's Kepler propagation from the periapsis."""
    mu, rp, v_inf = 398600.435507, 6578.137, 2.95
    times = [-4500.0, -60.0, 0.0, 600.0, 4500.0]
    js = run_js(
        f"const h = physics.hyperbola({mu}, {rp}, {v_inf}); return [h.b, data.map(h.at)];", times
    )
    v_peri = np.sqrt(v_inf**2 + 2 * mu / rp)
    assert js[0] == pytest.approx(impact_parameter(v_inf, rp, mu), rel=1e-9)
    for t, got in zip(times, js[1], strict=True):
        r, v = propagate_kepler(np.array([rp, 0, 0]), np.array([0, v_peri, 0]), t, mu)
        np.testing.assert_allclose([got["x"], got["y"]], r[:2], atol=1e-3)  # km
        assert got["speed"] == pytest.approx(np.linalg.norm(v), abs=1e-7)


def test_propagation_reaches_mars():
    """The drawn arc: matches Python's Kepler propagation, ends at Mars."""
    eph = StandishEphemeris()
    rows = random_transfers(20)
    js = run_js(
        """return data.map(([jd, days]) => {
            const s = physics.transfer(jd, days);
            const at = (w) => physics.propagate(s.r1, s.v1, w * days * physics.DAY);
            return [s.r1, s.v1, at(0.4), at(1)];
        });""",
        [(J2000 + t0 / DAY, dt / DAY) for t0, dt in rows],
    )
    for (t0, dt), (r1, v1, middle, end) in zip(rows, js, strict=True):
        r, v = propagate_kepler(np.array(r1), np.array(v1), 0.4 * dt, MU_SUN)
        np.testing.assert_allclose(middle["r"], r, atol=10.0)  # km
        np.testing.assert_allclose(middle["v"], v, atol=1e-5)
        np.testing.assert_allclose(end["r"], eph.state("mars", t0 + dt)[0], atol=500.0)


def test_calendar_2026_window():
    best = run_js(
        "const c = physics.windowCentres()[0];"
        "return physics.optimum(c - physics.SEARCH, c + physics.SEARCH);",
        None,
    )
    sol = V3PatchedModel().baseline()
    assert best["dv"] == pytest.approx(sol.dv_total, abs=1e-4)
    assert best["jd"] == pytest.approx(J2000 + sol.t0 / DAY, abs=1.0)
    assert best["days"] == pytest.approx(sol.dt / DAY, abs=2.0)


def test_impossible_transfers_are_null():
    assert run_js("return physics.transfer(data, 0);", J2000 + 9000) is None
    assert run_js("return physics.transfer(data, 200);", J2000 + 30_000) is None  # after 2050
