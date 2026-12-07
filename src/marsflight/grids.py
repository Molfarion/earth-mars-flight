"""Cached grids shared by the task scripts (results/cache/*.npz).

Each function names everything the result depends on in ``params``, so the
same grid computed by two scripts lands in one cache file.
"""

from pathlib import Path

import numpy as np

from marsflight import results
from marsflight.constants import DAY, DEG

# V1 porkchop (MODEL-V1-ANALYTIC.md §6.1): phase angle, deg x time of flight, days
V1_PHI0_RANGE = (-60.0, 120.0)
V1_DT_RANGE = (80.0, 450.0)


def _orbits(model) -> dict:
    return {"r_park": model.r_park, "r_target": model.r_target, "e_target": model.e_target}


def v1_porkchop(model, n: int, cache_dir: Path | None = None, refresh: bool = False) -> dict:
    """V1 fields on an n x n grid over V1_PHI0_RANGE x V1_DT_RANGE."""
    phi0 = np.linspace(*V1_PHI0_RANGE, n)
    dt = np.linspace(*V1_DT_RANGE, n)
    params = {
        "model": model.name,
        "phi0": [*V1_PHI0_RANGE, n],
        "dt": [*V1_DT_RANGE, n],
        **_orbits(model),
    }
    return results.cached(
        "v1_porkchop",
        lambda: model.grid(phi0 * DEG, dt * DAY),
        params,
        out_dir=cache_dir,
        refresh=refresh,
    )


def v1_phase_profile(model, n: int, cache_dir: Path | None = None, refresh: bool = False) -> dict:
    """Phi(phi0) of V1 (eq. 6.1) at n phase angles over V1_PHI0_RANGE, dt in V1_DT_RANGE."""
    phi0 = np.linspace(*V1_PHI0_RANGE, n)
    params = {
        "model": model.name,
        "phi0": [*V1_PHI0_RANGE, n],
        "dt": list(V1_DT_RANGE),
        **_orbits(model),
    }
    dt_range = (V1_DT_RANGE[0] * DAY, V1_DT_RANGE[1] * DAY)
    return results.cached(
        "v1_phase_profile",
        lambda: model.phase_profile(phi0 * DEG, dt_range),
        params,
        out_dir=cache_dir,
        refresh=refresh,
    )


def v3_porkchop(model, n: int, cache_dir: Path | None = None, refresh: bool = False) -> dict:
    """V3 porkchop over (departure date, time of flight): n x n over the model's window."""
    t0, dt = model.default_axes(n, n)
    params = {
        "model": model.name,
        "eph": type(model.eph).__name__,
        "t0": [*model.window, n],
        "dt": [*model.dt_range, n],
        **_orbits(model),
    }
    return results.cached(
        "v3_porkchop", lambda: model.grid(t0, dt), params, out_dir=cache_dir, refresh=refresh
    )
