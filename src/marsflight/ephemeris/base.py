"""Common interface for planetary ephemerides.

Every ephemeris (circular, Standish, DE440) implements the same small
protocol, so the rest of the package (Lambert, porkchop, N-body dynamics,
viewer export) never needs to know which source is in use.
"""

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Ephemeris(Protocol):
    """Source of heliocentric states of the bodies.

    Contract for all implementations:
      - frame: heliocentric ecliptic J2000 (V1/V2: the orbital plane is z = 0);
      - units: km, km/s;
      - time ``t``: seconds past J2000 (TDB), scalar or array;
      - output shape: (3,) for scalar ``t``, (N, 3) for array ``t`` of length N;
      - bodies: lowercase names, the same keys as ``constants.MU``
        ("earth", "mars", ...); the supported ones are listed in ``bodies``;
      - "earth" is Earth as the source provides it: the Earth-Moon barycenter
        for the circular and Standish ephemerides, the true Earth for DE440;
      - unknown body -> ValueError.
    """

    bodies: tuple[str, ...]

    def state(self, body: str, t) -> tuple[np.ndarray, np.ndarray]:
        """Position r (km) and velocity v (km/s) of ``body`` at time ``t``."""
        ...


def check_body(body: str, bodies: tuple[str, ...]) -> str:
    """Normalise a body name to lowercase and make sure it is supported.

    Returns the normalised name; raises ValueError for an unknown body.
    """
    name = body.lower()
    if name not in bodies:
        raise ValueError(f"unknown body {body!r}; available: {bodies}")
    return name
