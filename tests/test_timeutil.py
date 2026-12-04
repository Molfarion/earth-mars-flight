from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from numpy.testing import assert_allclose

from marsflight.constants import DAY, J2000_JD, JULIAN_CENTURY
from marsflight.timeutil import (
    J2000_EPOCH,
    datetime_from_jd,
    datetime_from_t,
    jd_from_datetime,
    jd_from_t,
    julian_centuries,
    t_from_datetime,
    t_from_jd,
)

# (date, JD) reference pairs
REFERENCE_DATES = [
    (datetime(2000, 1, 1, 12, 0, 0), 2_451_545.0),  # J2000 epoch
    # Curtis, Example 5.4 (book: 2453138.115); exact: 0h JD + 53130 s / 86400
    (datetime(2004, 5, 12, 14, 45, 30), 2_453_137.5 + 53_130 / 86_400),
    (datetime(1957, 10, 4, 19, 26, 24), 2_436_116.31),  # Meeus, Sputnik 1 launch
    (datetime(2026, 11, 1, 0, 0, 0), 2_461_345.5),  # midnight -> JD ends in .5
]

ROUND_TRIP_DATES = [
    datetime(2000, 1, 1, 12, 0, 0),
    datetime(2026, 11, 26, 7, 13, 42, 123_000),
    datetime(2027, 9, 15, 23, 59, 59),
    datetime(1999, 12, 31, 0, 0, 1),
    datetime(1850, 6, 1, 3, 4, 5),
]


@pytest.mark.parametrize(("dt", "jd"), REFERENCE_DATES)
def test_jd_from_datetime_reference(dt, jd):
    assert jd_from_datetime(dt) == pytest.approx(jd, abs=1e-6)


@pytest.mark.parametrize(("dt", "jd"), REFERENCE_DATES)
def test_datetime_from_jd_reference(dt, jd):
    assert abs(datetime_from_jd(jd) - dt) < timedelta(milliseconds=1)


def test_j2000_epoch_is_noon():
    assert J2000_EPOCH == datetime(2000, 1, 1, 12, 0, 0)
    assert jd_from_datetime(J2000_EPOCH) == J2000_JD
    assert t_from_datetime(J2000_EPOCH) == 0.0
    assert t_from_jd(J2000_JD) == 0.0
    assert jd_from_t(0.0) == J2000_JD


@pytest.mark.parametrize("dt", ROUND_TRIP_DATES)
def test_round_trip_via_t_is_exact(dt):
    assert datetime_from_t(t_from_datetime(dt)) == dt


@pytest.mark.parametrize("dt", ROUND_TRIP_DATES)
def test_round_trip_via_jd_within_float_resolution(dt):
    # float64 JD ~2.45e6 has a resolution of ~40 microseconds
    assert abs(datetime_from_jd(jd_from_datetime(dt)) - dt) < timedelta(milliseconds=1)


def test_t_and_jd_are_consistent():
    dt = datetime(2026, 12, 4, 18, 30, 0)
    assert t_from_jd(jd_from_datetime(dt)) == pytest.approx(t_from_datetime(dt), abs=1e-3)


def test_one_day_is_86400_seconds():
    assert t_from_jd(J2000_JD + 1.0) == DAY
    assert t_from_datetime(J2000_EPOCH + timedelta(days=1)) == DAY


def test_t_jd_round_trip_scalar():
    t = 8.5e8
    assert t_from_jd(jd_from_t(t)) == pytest.approx(t, abs=1e-4)


def test_array_support():
    jd = np.array([J2000_JD, J2000_JD + 0.5, J2000_JD + JULIAN_CENTURY])
    t = t_from_jd(jd)
    assert isinstance(t, np.ndarray)
    assert_allclose(t, [0.0, 43_200.0, JULIAN_CENTURY * DAY])
    assert_allclose(jd_from_t(t), jd)
    assert_allclose(julian_centuries(t), [0.0, 0.5 / JULIAN_CENTURY, 1.0])


def test_julian_centuries():
    assert julian_centuries(0.0) == 0.0
    assert julian_centuries(JULIAN_CENTURY * DAY) == pytest.approx(1.0)
    assert julian_centuries(-JULIAN_CENTURY * DAY) == pytest.approx(-1.0)
    # 2026-11-01 00:00 TDB: (2461345.5 - 2451545) / 36525
    t = t_from_datetime(datetime(2026, 11, 1))
    assert julian_centuries(t) == pytest.approx(9_800.5 / 36_525, rel=1e-12)


def test_dates_before_j2000_are_negative():
    assert t_from_datetime(datetime(1999, 1, 1)) < 0
    assert jd_from_datetime(datetime(1999, 1, 1)) < J2000_JD


@pytest.mark.parametrize("func", [jd_from_datetime, t_from_datetime])
def test_tz_aware_datetime_is_rejected(func):
    with pytest.raises(ValueError):
        func(datetime(2026, 1, 1, tzinfo=UTC))
