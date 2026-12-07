"""Physical constants and mission parameters.

Units used throughout the package: km, s, km/s, km^3/s^2, rad.
Conversions to days, degrees or AU happen only at the output stage.

Sources:
    [IAU2012]  IAU 2012 Resolution B2 (astronomical unit).
    [IAU2015]  IAU 2015 Resolution B3 (nominal solar values);
               Archinal et al., "Report of the IAU WG on Cartographic
               Coordinates and Rotational Elements: 2015", Celest. Mech.
               Dyn. Astr. 130:22 (2018) (planetary radii).
    [DE440]    Park et al., "The JPL Planetary and Lunar Ephemerides DE440
               and DE441", AJ 161:105 (2021); values as listed at
               https://ssd.jpl.nasa.gov/astro_par.html
    [WGS84]    NIMA TR8350.2, World Geodetic System 1984.
    [IAU1976]  Lieske et al. (1977), obliquity of the ecliptic at J2000
               (the value used by the SPICE frame ECLIPJ2000). JPL astro_par
               lists 84381.412" (Standish 1995) as its main value; the
               difference, 0.036" = 1.7e-7 rad, is ~40 km at Mars' distance.
    [STD]      E. M. Standish, "Keplerian Elements for Approximate Positions
               of the Major Planets", JPL SSD, Table 1 (1800 AD - 2050 AD),
               https://ssd.jpl.nasa.gov/planets/approx_pos.html

All values were checked against the JPL pages above on 2026-12-07.
"""

from typing import Final

import numpy as np

# ---------------------------------------------------------------------------
# Units and time
# ---------------------------------------------------------------------------

AU: Final = 149_597_870.7  # km, exact [IAU2012]
DAY: Final = 86_400.0  # s
JULIAN_YEAR: Final = 365.25  # days
JULIAN_CENTURY: Final = 36_525.0  # days
J2000_JD: Final = 2_451_545.0  # JD of 2000-01-01 12:00 TT (TDB)

DEG: Final = np.pi / 180.0  # rad per degree
ARCSEC: Final = DEG / 3600.0  # rad per arcsecond

SPEED_OF_LIGHT: Final = 299_792.458  # km/s, exact (SI)
G0: Final = 9.806_65e-3  # km/s^2, standard gravity (for I_sp, rocket equation)

# Mean obliquity of the ecliptic at J2000: 84381.448" = 23.439291111 deg [IAU1976]
OBLIQUITY_J2000: Final = 84_381.448 * ARCSEC  # rad

# ---------------------------------------------------------------------------
# Gravitational parameters GM, km^3/s^2 [DE440]
# For planets with moons (Mars, Jupiter, ...) the value is for the system
# (planet + satellites); for Mars the difference is ~1e-8 relative.
# ---------------------------------------------------------------------------

MU_SUN: Final = 132_712_440_041.279_42
MU_MERCURY: Final = 22_031.868_551
MU_VENUS: Final = 324_858.592
MU_EARTH: Final = 398_600.435_507
MU_MOON: Final = 4_902.800_118
MU_EARTH_MOON: Final = MU_EARTH + MU_MOON  # Earth-Moon barycenter
MU_MARS: Final = 42_828.375_816
MU_JUPITER: Final = 126_712_764.1
MU_SATURN: Final = 37_940_584.841_8
MU_URANUS: Final = 5_794_556.4
MU_NEPTUNE: Final = 6_836_527.100_58

MU: Final[dict[str, float]] = {
    "sun": MU_SUN,
    "mercury": MU_MERCURY,
    "venus": MU_VENUS,
    "earth": MU_EARTH,
    "moon": MU_MOON,
    "mars": MU_MARS,
    "jupiter": MU_JUPITER,
    "saturn": MU_SATURN,
    "uranus": MU_URANUS,
    "neptune": MU_NEPTUNE,
}

# ---------------------------------------------------------------------------
# Body radii, km
# Equatorial radii for Earth and Mars (used for orbit altitudes);
# the rest are used only for visualisation.
# ---------------------------------------------------------------------------

R_SUN: Final = 695_700.0  # nominal [IAU2015]
R_EARTH: Final = 6_378.137  # equatorial [WGS84]
R_MARS: Final = 3_396.19  # equatorial [IAU2015 WG]

RADIUS: Final[dict[str, float]] = {
    "sun": R_SUN,
    "mercury": 2_440.53,
    "venus": 6_051.8,
    "earth": R_EARTH,
    "moon": 1_737.4,
    "mars": R_MARS,
    "jupiter": 71_492.0,
    "saturn": 60_268.0,
    "uranus": 25_559.0,
    "neptune": 24_764.0,
}

# ---------------------------------------------------------------------------
# Mean heliocentric orbit radii for the circular coplanar models (V1, V2):
# semi-major axes at J2000 [STD]. Earth means the Earth-Moon barycenter.
# ---------------------------------------------------------------------------

A_EARTH: Final = 1.000_002_61 * AU  # km
A_MARS: Final = 1.523_710_34 * AU  # km

# ---------------------------------------------------------------------------
# Mission parameters (decisions in PLAN.md)
# ---------------------------------------------------------------------------

# Circular parking orbit at Earth
H_PARK_EARTH: Final = 200.0  # km altitude
R_PARK_EARTH: Final = R_EARTH + H_PARK_EARTH  # km radius

# Baseline target orbit at Mars: circular
H_ORBIT_MARS: Final = 400.0  # km altitude
R_ORBIT_MARS: Final = R_MARS + H_ORBIT_MARS  # km radius

# Alternative target orbit at Mars (task 5): elliptical capture orbit
H_PERI_MARS_ELLIPTIC: Final = 300.0  # km periapsis altitude
H_APO_MARS_ELLIPTIC: Final = 45_000.0  # km apoapsis altitude
