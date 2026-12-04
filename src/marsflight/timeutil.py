"""Time conversions.

Conventions:
    * Inside the package time is a float ``t``: seconds past J2000
      (2000-01-01 12:00:00), i.e. ``t = (JD - 2451545.0) * 86400``.
    * All dates are treated as TDB. ``datetime`` objects must be naive
      (no tzinfo); they are interpreted as TDB, not UTC. Mixing in UTC
      would shift positions by ~69 s * 30 km/s ~ 2000 km.
    * Functions working with ``t`` / JD accept scalars and numpy arrays;
      functions working with ``datetime`` are scalar only.
"""

from datetime import datetime, timedelta

from marsflight.constants import DAY, J2000_JD, JULIAN_CENTURY

J2000_EPOCH = datetime(2000, 1, 1, 12, 0, 0)
_ONE_DAY = timedelta(days=1)


def _check_naive(dt: datetime) -> None:
    if dt.tzinfo is not None:
        raise ValueError("datetime must be naive (interpreted as TDB), got tz-aware value")


def jd_from_datetime(dt: datetime) -> float:
    """Julian date of a naive (TDB) datetime."""
    _check_naive(dt)
    return J2000_JD + (dt - J2000_EPOCH) / _ONE_DAY


def datetime_from_jd(jd: float) -> datetime:
    """Naive (TDB) datetime of a Julian date (microsecond resolution)."""
    return J2000_EPOCH + timedelta(days=float(jd) - J2000_JD)


def t_from_jd(jd):
    """Seconds past J2000 from Julian date (scalar or array)."""
    return (jd - J2000_JD) * DAY


def jd_from_t(t):
    """Julian date from seconds past J2000 (scalar or array)."""
    return J2000_JD + t / DAY


def t_from_datetime(dt: datetime) -> float:
    """Seconds past J2000 of a naive (TDB) datetime."""
    _check_naive(dt)
    return (dt - J2000_EPOCH).total_seconds()


def datetime_from_t(t: float) -> datetime:
    """Naive (TDB) datetime from seconds past J2000."""
    return J2000_EPOCH + timedelta(seconds=float(t))


def julian_centuries(t):
    """Julian centuries past J2000 (scalar or array), as used by Standish elements."""
    return t / (JULIAN_CENTURY * DAY)
