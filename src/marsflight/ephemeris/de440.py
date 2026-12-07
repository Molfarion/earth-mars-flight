"""JPL DE440 ephemeris (stage 6: check of Standish, and planets for V4).

Reads the SPK kernel de440s.bsp (1849-2150) with jplephem. Positions in the
kernel are relative to the Solar System barycentre in ICRF; this class returns
heliocentric states in the J2000 ecliptic, km and km/s, like the other
ephemerides:

    r = R1(-eps) (r_body - r_sun),   eps = 84381.448" (the same as for Standish)

The ~0.02" frame bias between ICRF and the mean equator of J2000 is neglected
(1e-7 rad, ~20 km at Mars).

"earth" is the Earth-Moon barycentre (segment 3), as in Standish; "mars" is
the Mars system barycentre (segment 4: de440s has no Mars centre, the offset
is centimetres). Other planets are their system barycentres.

Download the kernel (~32 MB) into data/kernels/:
    https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de440s.bsp
"""

from pathlib import Path

import numpy as np
from jplephem.exceptions import OutOfRangeError
from jplephem.spk import SPK

from marsflight.constants import DAY, J2000_JD
from marsflight.ephemeris.base import check_body
from marsflight.frames import equatorial_to_ecliptic

KERNEL_URL = "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de440s.bsp"
DEFAULT_KERNEL = Path(__file__).resolve().parents[3] / "data" / "kernels" / "de440s.bsp"

_SUN = 10
_SEGMENT = {
    "mercury": 1,
    "venus": 2,
    "earth": 3,  # Earth-Moon barycentre
    "mars": 4,
    "jupiter": 5,
    "saturn": 6,
    "uranus": 7,
    "neptune": 8,
}

_ICRF_TO_ECLIPTIC = equatorial_to_ecliptic()


class DE440Ephemeris:
    """Heliocentric ecliptic J2000 states from a JPL SPK kernel (default de440s.bsp).

    Use as a context manager or call close(): the kernel file stays open
    (memory-mapped) while the object lives.
    """

    bodies: tuple[str, ...] = tuple(_SEGMENT)

    def __init__(self, path: Path | str = DEFAULT_KERNEL):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"SPK kernel not found: {path}. Download it from {KERNEL_URL} into data/kernels/"
            )
        self.path = path
        self._kernel = SPK.open(str(path))

    def close(self) -> None:
        self._kernel.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _barycentric(self, target: int, t):
        """Position (km) and velocity (km/s) relative to the SS barycentre, ICRF, shape (3, ...).

        The date goes in two parts (J2000 JD + days): a single JD ~2.46e6 would
        keep only ~40 us, i.e. ~1 m of the spacecraft-scale position.
        """
        try:
            r, v = self._kernel[0, target].compute_and_differentiate(J2000_JD, t / DAY)
        except OutOfRangeError as err:
            raise ValueError(f"DE440 kernel does not cover this date: {err}") from err
        return r, v / DAY  # km/day -> km/s

    def state(self, body: str, t) -> tuple[np.ndarray, np.ndarray]:
        """Position (km) and velocity (km/s): shape (3,) for scalar t, (N, 3) for array t."""
        body = check_body(body, self.bodies)
        t = np.asarray(t, dtype=float)
        r_b, v_b = self._barycentric(_SEGMENT[body], t)
        r_s, v_s = self._barycentric(_SUN, t)
        r = (r_b - r_s).T @ _ICRF_TO_ECLIPTIC.T  # (3,) or (3, N) -> (N, 3)
        v = (v_b - v_s).T @ _ICRF_TO_ECLIPTIC.T
        return r, v
