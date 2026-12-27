import re
import warnings
from functools import partial
from math import sqrt, tau

import numpy as np
import pytest
from astropy import time
from numpy import cos, radians, sin
from numpy.linalg import norm
from scipy.constants import kilo

from orbital import KeplerianElements, earth, venus
from orbital.bodies import Body
from orbital.constants import solar_mass_parameter, sun_mass
from orbital.utilities import (
    ConvergenceError,
    OrbitalWarning,
    Position,
    Velocity,
    angular_momentum,
    specific_orbital_energy,
)

J2000 = time.Time("J2000", scale="utc")

# The default relative tolerance of 1e-6 is about 10 m for positions.
approx = partial(pytest.approx, abs=5e-8)


def assert_uvw_matches(orbit):
    """Check that orbit's UVW matches U, V and W.

    This should always be true.
    """
    assert orbit.UVW[0] == approx(orbit.U)
    assert orbit.UVW[1] == approx(orbit.V)
    assert orbit.UVW[2] == approx(orbit.W)


def assert_time_equal(t1, t2):
    """Assert that two Time values match to the nearest second."""
    assert t1.strftime("%Y-%b-%d %H:%M:%S") == t2.strftime("%Y-%b-%d %H:%M:%S")


def test_circular():
    RADIUS = 10000000.0
    orbit = KeplerianElements(
        a=RADIUS, e=0.0, i=0.0, raan=0.0, arg_pe=0.0, M0=0.0, body=earth
    )
    assert orbit.a == approx(RADIUS)
    assert orbit.e == approx(0.0)
    assert orbit.i == approx(0.0)
    assert orbit.raan == approx(0.0)
    assert orbit.arg_pe == approx(0.0)
    assert orbit.M0 == approx(0.0)

    assert orbit.ref_epoch == J2000
    assert orbit.body == earth

    assert orbit.epoch == J2000
    assert orbit.t == approx(0.0)
    assert orbit.M == approx(0.0)
    assert orbit.E == approx(0.0)
    assert orbit.f == approx(0.0)

    assert orbit.r == approx(Position(RADIUS, 0, 0))
    assert orbit.v == approx(Velocity(0, sqrt(earth.mu / RADIUS), 0))

    # Manually calculate angular velocity and period of a circular orbit.
    assert orbit.n == approx(sqrt(earth.mu / RADIUS**3), abs=1e-15)
    assert orbit.T == approx(tau * sqrt(RADIUS**3 / earth.mu))
    assert orbit.fpa == approx(0.0)

    assert orbit.apocenter_radius == approx(RADIUS)
    assert orbit.pericenter_radius == approx(RADIUS)
    assert orbit.apocenter_altitude == approx(RADIUS - earth.mean_radius)
    assert orbit.pericenter_altitude == approx(RADIUS - earth.mean_radius)

    assert orbit.U == approx([1, 0, 0])
    assert orbit.V == approx([0, 1, 0])
    assert orbit.W == approx([0, 0, 1])
    assert_uvw_matches(orbit)


def test_circular_arg_pe():
    RADIUS = 10000000.0
    orbit = KeplerianElements(
        a=RADIUS, e=0.0, i=0.0, raan=0.0, arg_pe=radians(45), M0=0.0, body=earth
    )
    assert orbit.arg_pe == approx(radians(45))
    # The arg_pe gives the angle at the epoch, so these vectors should be
    # rotated 45°.
    assert orbit.r == approx(
        Position(RADIUS * 0.5 * sqrt(2), RADIUS * 0.5 * sqrt(2), 0)
    )
    assert orbit.v == approx(
        Velocity(
            -sqrt(earth.mu / RADIUS) * 0.5 * sqrt(2),
            sqrt(earth.mu / RADIUS) * 0.5 * sqrt(2),
            0,
        )
    )

    assert orbit.U == approx([0.5 * sqrt(2), 0.5 * sqrt(2), 0])
    assert orbit.V == approx([-0.5 * sqrt(2), 0.5 * sqrt(2), 0])
    assert orbit.W == approx([0, 0, 1])
    assert_uvw_matches(orbit)


@pytest.mark.parametrize(
    ("orbits", "anomaly", "U", "V"),
    [
        (0, 90, np.array([0, 1, 0]), np.array([-1, 0, 0])),
        (0.25, 180, np.array([-1, 0, 0]), np.array([0, -1, 0])),
        (0.5, 270, np.array([0, -1, 0]), np.array([1, 0, 0])),
        (1, 90, np.array([0, 1, 0]), np.array([-1, 0, 0])),
        (1.25, 180, np.array([-1, 0, 0]), np.array([0, -1, 0])),
        (-1.5, 270, np.array([0, -1, 0]), np.array([1, 0, 0])),
    ],
)
def test_anomaly_at_time(orbits, anomaly, U, V):
    RADIUS = 10000000.0
    orbit = KeplerianElements(a=RADIUS, M0=radians(90), body=earth)
    assert orbit.epoch == J2000
    assert orbit.t == approx(0.0)
    assert orbit.M == approx(radians(90))

    # Test all of the properties that change with time.
    orbit.t = orbit.T * orbits
    assert orbit.epoch == J2000 + time.TimeDelta(orbit.T * orbits, format="sec")
    # For a circular orbit, all three anomalies are the same.
    assert orbit.M == approx(radians(anomaly))
    assert orbit.E == approx(radians(anomaly))
    assert orbit.f == approx(radians(anomaly))
    assert orbit.r == approx(RADIUS * U)
    assert orbit.v == approx(sqrt(earth.mu / RADIUS) * V)
    assert orbit.fpa == approx(0.0)
    assert orbit.U == approx(U)
    assert orbit.V == approx(V)
    assert orbit.W == approx([0, 0, 1])
    assert_uvw_matches(orbit)


def test_zero():
    orbit = KeplerianElements(
        a=0.0, e=0.0, i=0.0, raan=0.0, arg_pe=0.0, M0=0.0, body=earth
    )
    assert orbit.a == approx(0.0)
    assert orbit.e == approx(0.0)
    assert orbit.i == approx(0.0)
    assert orbit.raan == approx(0.0)
    assert orbit.arg_pe == approx(0.0)
    assert orbit.M0 == approx(0.0)

    assert orbit.epoch == J2000
    assert orbit.t == approx(0.0)
    assert orbit.M == approx(0.0)
    assert orbit.E == approx(0.0)
    assert orbit.f == approx(0.0)

    assert orbit.r == approx(Position(0, 0, 0))
    # XXX Arguably, v should be the zero vector.
    with pytest.raises(ZeroDivisionError):
        _ = orbit.v

    # XXX Arguably, n should be infinity.
    with pytest.raises(ZeroDivisionError):
        _ = orbit.n
    # XXX If n is infinity, T should be 0.0.
    with pytest.raises(ZeroDivisionError):
        _ = orbit.T
    assert orbit.fpa == approx(0.0)

    assert orbit.apocenter_radius == approx(0.0)
    assert orbit.pericenter_radius == approx(0.0)
    assert orbit.apocenter_altitude == approx(-earth.mean_radius)
    assert orbit.pericenter_altitude == approx(-earth.mean_radius)

    assert orbit.U == approx([1, 0, 0])
    assert orbit.V == approx([0, 1, 0])
    assert orbit.W == approx([0, 0, 1])
    assert_uvw_matches(orbit)


def test_inclined():
    RADIUS = 10000000.0
    orbit = KeplerianElements(
        a=RADIUS,
        e=0.0,
        i=radians(45),
        raan=radians(90),
        arg_pe=0.0,
        M0=0.0,
        body=earth,
    )
    assert orbit.a == approx(RADIUS)
    assert orbit.e == approx(0.0)
    assert orbit.i == approx(radians(45))
    assert orbit.raan == approx(radians(90))
    assert orbit.arg_pe == approx(0.0)
    assert orbit.M0 == approx(0.0)

    assert orbit.epoch == J2000
    assert orbit.t == approx(0.0)
    assert orbit.M == approx(0.0)
    assert orbit.E == approx(0.0)
    assert orbit.f == approx(0.0)

    assert orbit.r == approx(Position(0, RADIUS, 0))
    assert orbit.v == approx(
        Velocity(
            -sqrt(earth.mu / RADIUS) * 0.5 * sqrt(2),
            0,
            sqrt(earth.mu / RADIUS) * 0.5 * sqrt(2),
        )
    )

    # n, T, apsides do not change when an inclination is introduced.
    assert orbit.n == approx(sqrt(earth.mu / RADIUS**3), abs=1e-15)
    assert orbit.T == approx(tau * sqrt(RADIUS**3 / earth.mu))
    assert orbit.fpa == approx(0.0)

    assert orbit.apocenter_radius == approx(RADIUS)
    assert orbit.pericenter_radius == approx(RADIUS)
    assert orbit.apocenter_altitude == approx(RADIUS - earth.mean_radius)
    assert orbit.pericenter_altitude == approx(RADIUS - earth.mean_radius)

    assert orbit.U == approx([0, 1, 0])
    assert orbit.V == approx([-0.5 * sqrt(2), 0, 0.5 * sqrt(2)])
    assert orbit.W == approx([0.5 * sqrt(2), 0, 0.5 * sqrt(2)])
    assert_uvw_matches(orbit)

    # Advance time: 1/4 of the way around.
    orbit.t = orbit.T * 0.25
    assert orbit.M == approx(radians(90))
    assert orbit.E == approx(radians(90))
    assert orbit.f == approx(radians(90))
    assert orbit.r == approx(
        Position(-RADIUS * 0.5 * sqrt(2), 0, RADIUS * 0.5 * sqrt(2))
    )
    assert orbit.v == approx(Velocity(0, -sqrt(earth.mu / RADIUS), 0))
    assert orbit.fpa == approx(0.0)
    assert orbit.U == approx([-0.5 * sqrt(2), 0, 0.5 * sqrt(2)])
    assert orbit.V == approx([0, -1, 0])
    assert orbit.W == approx([0.5 * sqrt(2), 0, 0.5 * sqrt(2)])
    assert_uvw_matches(orbit)


def test_elliptical():
    A = 10000000.0
    orbit = KeplerianElements(
        a=A, e=0.75, i=0.0, raan=0.0, arg_pe=0.0, M0=0.0, body=earth
    )
    assert orbit.a == approx(A)
    assert orbit.e == approx(0.75)
    assert orbit.i == approx(0.0)
    assert orbit.raan == approx(0.0)
    assert orbit.arg_pe == approx(0.0)
    assert orbit.M0 == approx(0.0)

    assert orbit.epoch == J2000
    assert orbit.t == approx(0.0)
    assert orbit.M == approx(0.0)
    assert orbit.E == approx(0.0)
    assert orbit.f == approx(0.0)

    assert orbit.r == approx(Position(2500000, 0, 0))
    assert orbit.v == approx(Velocity(0, 16703.90101294, 0))

    # Angular velocity and period are the same as for a circular orbit.
    assert orbit.n == approx(sqrt(earth.mu / A**3), abs=1e-15)
    assert orbit.T == approx(tau * sqrt(A**3 / earth.mu))
    assert orbit.fpa == approx(0.0)

    assert orbit.apocenter_radius == approx(17500000.0)
    assert orbit.pericenter_radius == approx(2500000.0)
    assert orbit.apocenter_altitude == approx(17500000.0 - earth.mean_radius)
    assert orbit.pericenter_altitude == approx(2500000.0 - earth.mean_radius)

    assert orbit.U == approx([1, 0, 0])
    assert orbit.V == approx([0, 1, 0])
    assert orbit.W == approx([0, 0, 1])
    assert_uvw_matches(orbit)


def test_elliptical_extreme_e():
    A = 500.0
    e = 0.99999999
    orbit = KeplerianElements(a=A, e=e, i=0.0, raan=0.0, arg_pe=0.0, M0=0.0, body=earth)
    assert orbit.a == approx(A)
    assert orbit.e == approx(e)
    assert orbit.i == approx(0.0)
    assert orbit.raan == approx(0.0)
    assert orbit.arg_pe == approx(0.0)
    assert orbit.M0 == approx(0.0)

    assert orbit.epoch == J2000
    assert orbit.t == approx(0.0)
    assert orbit.M == approx(0.0)
    assert orbit.E == approx(0.0)
    assert orbit.f == approx(0.0)


@pytest.mark.xfail(
    raises=ConvergenceError,
    strict=True,
    reason="does not converge in utilities.MAX_ITERATIONS (100); converges with 100000",
)
def test_elliptical_extreme_e_convergence():
    # The Kepler solver converges slowly when e is near 1 and M is near 360°.
    orbit = KeplerianElements(a=500.0, e=0.99999999, M0=radians(359.9), body=earth)
    assert orbit.M == approx(radians(359.9))
    assert orbit.E == approx(radians(347.454759))
    assert orbit.f == approx(radians(180.073718))


def test_elliptical_times():
    A = 10000000.0
    orbit = KeplerianElements(a=A, e=0.75, body=earth)
    # Test all of the properties that change with time.
    # At periapsis.
    assert orbit.t == approx(0.0)
    assert orbit.M == approx(0.0)
    assert orbit.E == approx(0.0)
    assert orbit.f == approx(0.0)
    assert orbit.r == approx(Position(2500000, 0, 0))
    assert orbit.v == approx(Velocity(0, 16703.90101294, 0))
    assert orbit.fpa == approx(0.0)
    assert orbit.U == approx([1, 0, 0])
    assert orbit.V == approx([0, 1, 0])
    assert orbit.W == approx([0, 0, 1])
    assert_uvw_matches(orbit)

    # 1/4 of the period has elapsed (more than a quarter of the way around).
    orbit.t = orbit.T * 0.25
    assert orbit.M == approx(radians(90))
    assert orbit.E == approx(radians(125.140095))
    assert orbit.f == approx(radians(157.802569))
    assert orbit.r == approx(Position(-13255776.4031414, 5408888.899183, 0))
    assert orbit.v == approx(Velocity(-3606.1267047, -1678.8615886, 0))
    assert orbit.fpa == approx(radians(42.837854))
    assert orbit.U == approx([-0.9258875, 0.3777993, 0])
    assert orbit.V == approx([-0.3777993, -0.9258875, 0])
    assert orbit.W == approx([0, 0, 1])
    assert_uvw_matches(orbit)

    # 1/2 of the period has elapsed, half way around (at apoapsis).
    orbit.t = orbit.T * 0.5
    assert orbit.M == approx(radians(180))
    assert orbit.E == approx(radians(180))
    assert orbit.f == approx(radians(180))
    assert orbit.r == approx(Position(-17500000, 0, 0))
    assert orbit.v == approx(Velocity(0, -2386.2715733, 0))
    assert orbit.fpa == approx(0.0)
    assert orbit.U == approx([-1, 0, 0])
    assert orbit.V == approx([0, -1, 0])
    assert orbit.W == approx([0, 0, 1])
    assert_uvw_matches(orbit)


@pytest.mark.parametrize("orbits", [0.1, 0.4, 0.8])
@pytest.mark.parametrize(
    ("e", "i", "raan", "arg_pe"),
    [
        pytest.param(0.1, radians(30), radians(40), radians(60), id="prograde"),
        pytest.param(0.7, radians(63.4), radians(200), radians(270), id="Molniya"),
        pytest.param(0.3, radians(120), radians(310), radians(135), id="retrograde"),
    ],
)
def test_motion(e, i, raan, arg_pe, orbits):
    A = 26600 * kilo
    orbit = KeplerianElements(a=A, e=e, i=i, raan=raan, arg_pe=arg_pe, body=earth)
    orbit.t = orbit.T * orbits
    r = orbit.r
    v = orbit.v

    # Energy and angular momentum do not change with time.
    assert specific_orbital_energy(r, v, earth.mu) == pytest.approx(
        -earth.mu / (2 * A), rel=1e-12
    )
    assert angular_momentum(r, v) == pytest.approx(
        sqrt(earth.mu * A * (1 - e**2)) * orbit.W, rel=1e-12
    )
    assert sin(orbit.fpa) == approx(np.dot(r, v) / (norm(r) * norm(v)))
    assert_uvw_matches(orbit)

    # A centered 1 s finite difference of position approximates velocity.
    orbit.t += 0.5
    end = orbit.r
    orbit.t -= 1
    start = orbit.r
    assert v == approx(end - start, abs=1e-4)


def test_apsides():
    orbit = KeplerianElements.with_period(90 * 60, e=0.1, body=earth)

    # Test that only general and specific apside attributes work.
    with pytest.raises(AttributeError, match="no attribute 'apohelion_radius'"):
        _ = orbit.apohelion_radius
    with pytest.raises(AttributeError):
        _ = orbit.perihelion_radius
    assert orbit.apocenter_radius == orbit.apogee_radius
    assert orbit.pericenter_radius == orbit.perigee_radius
    assert orbit.apocenter_altitude == orbit.apogee_altitude
    assert orbit.pericenter_altitude == orbit.perigee_altitude

    # Ensure earth apsides haven't been added to class definition dynamically.
    venusian_orbit = KeplerianElements.with_period(90 * 60, e=0.1, body=venus)
    with pytest.raises(AttributeError):
        _ = venusian_orbit.apogee_radius
    with pytest.raises(AttributeError):
        _ = venusian_orbit.perigee_radius

    # Test multiple apsis names
    assert venusian_orbit.apocenter_radius == venusian_orbit.apocytherion_radius
    assert venusian_orbit.pericenter_radius == venusian_orbit.perikrition_radius
    assert venusian_orbit.apocenter_altitude == venusian_orbit.apokrition_altitude
    assert venusian_orbit.pericenter_altitude == venusian_orbit.pericytherean_altitude


def test_str():
    orbit = KeplerianElements.with_period(
        2 * 60 * 60,
        e=0.125,
        i=radians(10),
        raan=radians(20),
        arg_pe=radians(30),
        M0=radians(40),
        body=earth,
        ref_epoch=time.Time("2024-03-01 06:00:00", scale="utc"),
    )
    orbit.t = 30 * 60
    assert dict(re.findall(r"\((\w+)\) += +(.+)", str(orbit))) == {
        "a": "8058.997 km",
        "e": "0.125000",
        "i": "10.0 deg",
        "raan": "20.0 deg",
        "arg_pe": "30.0 deg",
        "M0": "40.0 deg",
        "T": "2:00:00",
        "ref_epoch": "2024-03-01 06:00:00.000",
        "M": "130.0 deg",
        "t": "0:30:00",
        "epoch": "2024-03-01 06:30:00.000",
    }


@pytest.mark.parametrize(
    "create_orbit",
    [
        pytest.param(partial(KeplerianElements, 10000000.0, e=0.1), id="a"),
        pytest.param(
            partial(KeplerianElements.with_altitude, 500 * kilo, e=0.1), id="altitude"
        ),
        pytest.param(
            partial(KeplerianElements.with_period, 2 * 60 * 60, e=0.1), id="period"
        ),
        pytest.param(
            partial(
                KeplerianElements.with_apside_altitudes,
                9000000.0 - earth.mean_radius,
                11000000.0 - earth.mean_radius,
            ),
            id="apside altitudes",
        ),
        pytest.param(
            partial(KeplerianElements.with_apside_radii, 9000000.0, 11000000.0),
            id="apside radii",
        ),
    ],
)
def test_other_elements(create_orbit):
    REF_EPOCH = time.Time("2024-03-01 06:00:00", scale="utc")
    orbit = create_orbit(
        i=radians(10),
        raan=radians(20),
        arg_pe=radians(30),
        M0=radians(40),
        body=earth,
        ref_epoch=REF_EPOCH,
    )
    assert orbit.e == approx(0.1)
    assert orbit.i == approx(radians(10))
    assert orbit.raan == approx(radians(20))
    assert orbit.arg_pe == approx(radians(30))
    assert orbit.M0 == approx(radians(40))
    assert orbit.M == approx(radians(40))
    assert orbit.ref_epoch == REF_EPOCH
    assert orbit.epoch == REF_EPOCH


def test_mean_motion():
    """Test setting the mean motion, and its associated effects on a and M0."""
    orbit = KeplerianElements.with_altitude(500 * kilo, M0=radians(35), body=earth)

    # Propagate to set t nonzero to test M0 fix when a is set.
    orbit.propagate_anomaly_by(M=radians(10))

    new_n = 0.5 * orbit.n
    orbit.n = new_n

    # While we're here, test n set correctly.
    assert orbit.n == approx(new_n, abs=1e-15)

    # Test that fixed M0 allows correct propagation.
    orbit.propagate_anomaly_to(M=radians(40))
    assert orbit.M == approx(radians(40))


# TODO: This isn't the best example, as most of the cases below get a
# negative periapsis altitude because it's so close to the earth.
@pytest.mark.parametrize(
    ("e", "M0", "a", "pericenter_altitude", "apocenter_altitude"),
    [
        pytest.param(
            0.0, 0.0, 10000.0 + earth.mean_radius, 10000.0, 10000.0, id="circular"
        ),
        pytest.param(0.75, 0.0, 25524000.0, 10000.0, 38296000.0, id="elliptical"),
        pytest.param(
            0.75,
            radians(35),
            7694463.733384307,
            -4447384.066653923,
            7094311.533422537,
            id="elliptical, nonzero M0",
        ),
    ],
)
def test_with_altitude(e, M0, a, pericenter_altitude, apocenter_altitude):
    ALTITUDE = 10000.0
    orbit = KeplerianElements.with_altitude(ALTITUDE, e=e, M0=M0, body=earth)
    assert norm(orbit.r) == approx(ALTITUDE + earth.mean_radius)
    assert orbit.apocenter_radius == approx(apocenter_altitude + earth.mean_radius)
    assert orbit.pericenter_radius == approx(pericenter_altitude + earth.mean_radius)
    assert orbit.apocenter_altitude == approx(apocenter_altitude)
    assert orbit.pericenter_altitude == approx(pericenter_altitude)
    assert orbit.a == approx(a)
    assert orbit.e == approx(e)
    assert orbit.i == approx(0.0)
    assert orbit.raan == approx(0.0)
    assert orbit.arg_pe == approx(0.0)
    assert orbit.M0 == approx(M0)
    assert orbit.M == approx(M0)

    assert orbit.ref_epoch == J2000
    assert orbit.body == earth
    assert orbit.t == approx(0.0)


def test_with_period():
    orbit = KeplerianElements.with_period(2 * 60 * 60, M0=radians(35), body=earth)
    assert orbit.T == approx(2 * 60 * 60)

    assert orbit.a == approx(8058997.3045416)
    assert orbit.e == approx(0.0)
    assert orbit.i == approx(0.0)
    assert orbit.raan == approx(0.0)
    assert orbit.arg_pe == approx(0.0)
    assert orbit.M0 == approx(radians(35))

    assert orbit.ref_epoch == J2000
    assert orbit.body == earth
    assert orbit.t == approx(0.0)

    # TODO: These should be part of separate tests, as they have nothing to
    # do with with_period.
    # Propagate to set t nonzero to test M0 fix when a is set.
    orbit.propagate_anomaly_by(M=radians(10))

    new_T = 3 * 60 * 60
    orbit.T = new_T

    # While we're here, test n set correctly.
    assert orbit.T == approx(new_T)

    # Test that fixed M0 allows correct propagation.
    orbit.propagate_anomaly_to(M=radians(40))
    assert orbit.M == approx(radians(40))


@pytest.mark.parametrize(
    ("altitudes", "a", "e"),
    [
        pytest.param(
            (10000.0, 10000.0), 10000.0 + earth.mean_radius, 0.0, id="circular"
        ),
        pytest.param((10000.0, 38296000.0), 25524000.0, 0.75, id="elliptical"),
        pytest.param((38296000.0, 10000.0), 25524000.0, 0.75, id="reversed"),
    ],
)
def test_with_apside_altitudes(altitudes, a, e):
    orbit = KeplerianElements.with_apside_altitudes(*altitudes, body=earth)
    assert orbit.apocenter_radius == approx(max(altitudes) + earth.mean_radius)
    assert orbit.pericenter_radius == approx(min(altitudes) + earth.mean_radius)
    assert orbit.apocenter_altitude == approx(max(altitudes))
    assert orbit.pericenter_altitude == approx(min(altitudes))
    assert orbit.a == approx(a)
    assert orbit.e == approx(e)
    assert orbit.i == approx(0.0)
    assert orbit.raan == approx(0.0)
    assert orbit.arg_pe == approx(0.0)
    assert orbit.M0 == approx(0.0)

    assert orbit.ref_epoch == J2000
    assert orbit.body == earth
    assert orbit.t == approx(0.0)


@pytest.mark.parametrize(
    ("radii", "a", "e"),
    [
        pytest.param((10000000.0, 10000000.0), 10000000.0, 0.0, id="circular"),
        pytest.param((10000000.0, 20000000.0), 15000000.0, 1 / 3, id="elliptical"),
        pytest.param((20000000.0, 10000000.0), 15000000.0, 1 / 3, id="reversed"),
    ],
)
def test_with_apside_radii(radii, a, e):
    orbit = KeplerianElements.with_apside_radii(*radii, body=earth)
    assert orbit.apocenter_radius == approx(max(radii))
    assert orbit.pericenter_radius == approx(min(radii))
    assert orbit.apocenter_altitude == approx(max(radii) - earth.mean_radius)
    assert orbit.pericenter_altitude == approx(min(radii) - earth.mean_radius)
    assert orbit.a == approx(a)
    assert orbit.e == approx(e)
    assert orbit.i == approx(0.0)
    assert orbit.raan == approx(0.0)
    assert orbit.arg_pe == approx(0.0)
    assert orbit.M0 == approx(0.0)

    assert orbit.ref_epoch == J2000
    assert orbit.body == earth
    assert orbit.t == approx(0.0)


def test_from_state_vector_circular():
    # Circular orbit.
    RADIUS = 10000000.0
    R = Position(RADIUS, 0, 0)
    V = Velocity(0, sqrt(earth.mu / RADIUS), 0)

    orbit = KeplerianElements.from_state_vector(R, V, body=earth)
    assert orbit.r == approx(R)
    assert orbit.v == approx(V)
    assert orbit.a == approx(RADIUS)
    assert orbit.e == approx(0.0)
    assert orbit.i == approx(0.0)
    assert orbit.raan == approx(0.0)
    assert orbit.arg_pe == approx(0.0)
    assert orbit.M0 == approx(0.0)

    assert orbit.ref_epoch == J2000
    assert orbit.body == earth
    assert orbit.t == approx(0.0)

    # 1/4 of the way around.
    R = Position(0, RADIUS, 0)
    V = Velocity(-sqrt(earth.mu / RADIUS), 0, 0)
    orbit = KeplerianElements.from_state_vector(R, V, body=earth)
    assert orbit.r == approx(R)
    assert orbit.v == approx(V)
    assert orbit.a == approx(RADIUS)
    assert orbit.e == approx(0.0)
    assert orbit.i == approx(0.0)
    assert orbit.raan == approx(0.0)
    assert orbit.arg_pe == approx(0.0)
    # t is always 0; instead it is expected to set M0.
    assert orbit.M0 == approx(radians(90))
    assert orbit.t == approx(0.0)
    assert orbit.M == approx(radians(90))


@pytest.mark.parametrize(
    ("r", "v", "message"),
    [
        pytest.param(
            Position(0, 0, 0), Velocity(0, 0, 0), "zero or parallel", id="zero"
        ),
        # Faster than escape velocity.
        pytest.param(
            Position(10000000, 0, 0),
            Velocity(0, 10000, 0),
            "circular or elliptical",
            id="hyperbolic",
        ),
        # Escape velocity. With this radius, a rounding error makes e slightly
        # less than 1.
        pytest.param(
            Position(14000000, 0, 0),
            Velocity(0, sqrt(2 * earth.mu / 14000000), 0),
            "circular or elliptical",
            id="parabolic",
        ),
        pytest.param(
            Position(10000000, 0, 0),
            Velocity(0, float("nan"), 0),
            "circular or elliptical",
            id="nan",
        ),
    ],
)
def test_from_state_vector_invalid(r, v, message):
    with pytest.raises(ValueError, match=message):
        KeplerianElements.from_state_vector(r, v, body=earth)


def test_from_state_vector_circular_retrograde():
    # Circular orbit, retrograde.
    # Regression test for https://github.com/RazerM/orbital/issues/18.
    RADIUS = 10000000.0
    R = Position(RADIUS, 0, 0)
    V = Velocity(0, -sqrt(earth.mu / RADIUS), 0)

    orbit = KeplerianElements.from_state_vector(R, V, body=earth)
    assert orbit.r == approx(R)
    assert orbit.v == approx(V)
    assert orbit.a == approx(RADIUS)
    assert orbit.e == approx(0.0)
    assert orbit.i == approx(radians(180))
    assert orbit.raan == approx(0.0)
    assert orbit.arg_pe == approx(0.0)
    assert orbit.M0 == approx(0.0)

    assert orbit.ref_epoch == J2000
    assert orbit.body == earth
    assert orbit.t == approx(0.0)


def test_from_state_vector_inclined():
    # Inclined circular orbit, 1/4 of the way around.
    # Regression test for https://github.com/RazerM/orbital/issues/38.
    RADIUS = 10000000.0
    R = Position(-RADIUS * 0.5 * sqrt(2), 0, RADIUS * 0.5 * sqrt(2))
    V = Velocity(0, -sqrt(earth.mu / RADIUS), 0)

    orbit = KeplerianElements.from_state_vector(R, V, body=earth)
    assert orbit.r == approx(R)
    assert orbit.v == approx(V)
    assert orbit.a == approx(RADIUS)
    assert orbit.e == approx(0.0)
    assert orbit.i == approx(radians(45))
    assert orbit.raan == approx(radians(90))
    assert orbit.arg_pe == approx(0.0)
    assert orbit.M0 == approx(radians(90))

    assert orbit.ref_epoch == J2000
    assert orbit.body == earth
    assert orbit.t == approx(0.0)


def test_from_state_vector_elliptical():
    # Elliptical orbit, at periapsis.
    R = Position(2500000, 0, 0)
    V = Velocity(0, 16703.9010129, 0)

    orbit = KeplerianElements.from_state_vector(R, V, body=earth)
    assert orbit.r == approx(R)
    assert orbit.v == approx(V)
    assert orbit.a == approx(10000000.0, abs=5e-4)
    assert orbit.e == approx(0.75)
    assert orbit.i == approx(0.0)
    assert orbit.raan == approx(0.0)
    assert orbit.arg_pe == approx(0.0)
    assert orbit.M0 == approx(0.0)

    assert orbit.ref_epoch == J2000
    assert orbit.body == earth
    assert orbit.t == approx(0.0)

    # Elliptical orbit, 1/4 of the period elapsed.
    # With fewer digits, arg_pe would be just below 360° instead of 0.
    R = Position(-13255776.403141372, 5408888.899183031, 0)
    V = Velocity(-3606.126704720419, -1678.861588587069, 0)
    orbit = KeplerianElements.from_state_vector(R, V, body=earth)
    assert orbit.r == approx(R, abs=1.5e-4)
    assert orbit.v == approx(V)
    assert orbit.a == approx(10000000.0, abs=5e-4)
    assert orbit.e == approx(0.75)
    assert orbit.i == approx(0.0)
    assert orbit.raan == approx(0.0)
    assert orbit.arg_pe == approx(0.0)
    assert orbit.M0 == approx(radians(90))
    assert orbit.t == approx(0.0)
    assert orbit.M == approx(radians(90))


def test_from_state_vector_elliptical_arg_pe_gt_180():
    # Elliptical orbit, at periapsis, with arg_pe > 180°.
    # Regression test for https://github.com/RazerM/orbital/issues/39.
    R = Position(0, -2500000, 0)
    V = Velocity(16703.9010129, 0, 0)

    orbit = KeplerianElements.from_state_vector(R, V, body=earth)
    assert orbit.r == approx(R)
    assert orbit.v == approx(V)
    assert orbit.a == approx(10000000.0, abs=5e-4)
    assert orbit.e == approx(0.75)
    assert orbit.i == approx(0.0)
    assert orbit.raan == approx(0.0)
    assert orbit.arg_pe == approx(radians(270.0))
    assert orbit.M0 == approx(0.0)

    assert orbit.ref_epoch == J2000
    assert orbit.body == earth
    assert orbit.t == approx(0.0)


def test_from_state_vector_elliptical_almost_flat():
    # Elliptical orbit, at periapsis, arg_pe = 270°.
    # Almost zero inclination, but Z is very slightly negative.
    # Regression test for https://github.com/RazerM/orbital/issues/44
    # The issue is that the inclination is so small, acos would return 0,
    # but the eccentricity vector's Z coordinate is very slightly negative,
    # which would flip arg_pe erroneously.
    R = Position(0, 2500000, -0.01)
    V = Velocity(-16703.901013, 0, 0)

    orbit = KeplerianElements.from_state_vector(R, V, body=earth)
    assert orbit.r == approx(R)
    assert orbit.v == approx(V)
    assert orbit.a == approx(10000000.0, abs=5e-3)
    assert orbit.e == approx(0.75)
    assert orbit.i == approx(0.01 / 2500000, abs=5e-16)
    # The ascending node is at -X, and periapsis is 270° further on.
    assert orbit.raan == approx(radians(180.0))
    assert orbit.arg_pe == approx(radians(270.0))
    assert orbit.M0 == approx(0.0)
    assert orbit.t == approx(0.0)


def test_from_state_vector_f_at_periapsis():
    # Elliptical orbit, inclined, at periapsis.
    # Regression test for https://github.com/RazerM/orbital/issues/40.
    # In this particular case, the above bug would cause f to be nan due to
    # floating point rounding errors.
    R = Position(0, -1767766.952966369, -1767766.952966369)
    V = Velocity(16703.901013, 0, 0)

    orbit = KeplerianElements.from_state_vector(R, V, body=earth)
    assert orbit.r == approx(R)
    assert orbit.v == approx(V)
    assert orbit.a == approx(10000000.0, abs=5e-3)
    assert orbit.e == approx(0.75)
    assert orbit.i == approx(radians(45))
    assert orbit.raan == approx(0.0)
    assert orbit.arg_pe == approx(radians(270.0))
    assert orbit.M0 == approx(0.0)

    assert orbit.ref_epoch == J2000
    assert orbit.body == earth
    assert orbit.t == approx(0.0)


def test_from_state_vector_before_periapsis():
    # Very eccentric orbit, so close to periapsis that a rounding error
    # makes the mean anomaly 360°.
    R = Position(10000000, 0, 0)
    V = Velocity(-0.0000006, 8928.6, 0)

    orbit = KeplerianElements.from_state_vector(R, V, body=earth)
    assert orbit.M0 == approx(0.0)


def test_from_state_vector_iss():
    # ISS (Zarya) from 2008-09-20 12:25:40
    # Source: SGP4 parsed TLE example from
    # https://en.wikipedia.org/wiki/Two-line_element_set
    # (This is the same state vector used by test_from_tle below.)
    # Used as a real-world smoke test, just ensure that the vectors
    # round-trip.
    R = Position(4083902.4635207, -993631.9996058, 5243603.6653708)
    V = Velocity(2512.8372952, 7259.888525, -583.7785365)
    orbit = KeplerianElements.from_state_vector(R, V, body=earth)
    assert orbit.r == approx(R)
    assert orbit.v == approx(V)


@pytest.mark.parametrize(
    ("r", "v"),
    [
        pytest.param(
            Position(10000000, 0, 0),
            Velocity(0, 6313.4811435530555, 0),
            id="circular flat, prograde",
        ),
        pytest.param(
            Position(0, -10000000, 0),
            Velocity(6313.4811435530555, 0, 0),
            id="circular flat, f > 180 deg",
        ),
        pytest.param(
            Position(10000000, 0, 0),
            Velocity(0, -6313.4811435530555, 0),
            id="circular flat, retrograde",
        ),
        pytest.param(
            Position(10000000, 0, 0),
            Velocity(0, 4464.305329499764, 4464.305329499764),
            id="circular inclined, prograde",
        ),
        pytest.param(
            Position(-7071067.811865476, 0, 7071067.811865476),
            Velocity(0, -6313.4811435530555, 0),
            id="circular inclined, prograde (raan 90 deg, M0 90 deg)",
        ),
        pytest.param(
            Position(0, -10000000, 0),
            Velocity(4464.305329499764, 0, 4464.305329499764),
            id="circular inclined, raan > 180 deg",
        ),
        pytest.param(
            Position(0, -7071067.811865476, -7071067.811865476),
            Velocity(6313.4811435530555, 0, 0),
            id="circular inclined, f > 180 deg",
        ),
        pytest.param(
            Position(10000000, 0, 0),
            Velocity(0, 0, 6313.4811435530555),
            id="circular polar",
        ),
        pytest.param(
            Position(2500000, 0, 0),
            Velocity(0, 16703.901013, 0),
            id="elliptical flat (e=0.75), prograde",
        ),
        pytest.param(
            Position(0, 2500000, 0),
            Velocity(-16703.901013, 0, 0),
            id="elliptical flat (e=0.75), prograde, arg_pe = 90 deg, at periapsis",
        ),
        pytest.param(
            Position(0, 2500000, 0.000000001),
            Velocity(-16703.901013, 0, 0),
            id="elliptical almost-flat (e=0.75, i ~= 0 but Z slightly positive)",
        ),
        pytest.param(
            Position(0, 2500000, -0.000000001),
            Velocity(-16703.901013, 0, 0),
            id="elliptical almost-flat (e=0.75, i ~= 0 but Z slightly negative)",
        ),
        pytest.param(
            Position(0, -2500000, 0),
            Velocity(16703.901013, 0, 0),
            id="elliptical flat (e=0.75), arg_pe > 180 deg",
        ),
        pytest.param(
            Position(2500000, 0, 0),
            Velocity(0, -16703.901013, 0),
            id="elliptical flat (e=0.75), retrograde",
        ),
        pytest.param(
            Position(0, -2500000, 0),
            Velocity(-16703.901013, 0, 0),
            id="elliptical flat (e=0.75), retrograde, arg_pe = 90 deg, at periapsis",
        ),
        pytest.param(
            Position(0, -2500000, 0),
            Velocity(-10000.0, 0, 0),
            id="elliptical flat, retrograde, arg_pe = 270 deg, at apoapsis",
        ),
        pytest.param(
            Position(0, 0, 7000000),
            Velocity(7800, 0, 0),
            id="elliptical polar, integers",
        ),
        pytest.param(
            Position(-13255776.4031414, -5408888.899183, 0),
            Velocity(3606.1267047, -1678.8615886, 0),
            id="elliptical flat (e=0.75), f > 180 deg",
        ),
        pytest.param(
            Position(2500000, 0, 0),
            Velocity(0, 11811.441678561141, 11811.441678561141),
            id="elliptical inclined",
        ),
        pytest.param(
            Position(2500000, 0, 0),
            Velocity(0, -11811.441678561141, 11811.441678561141),
            id="elliptical inclined, retrograde",
        ),
        pytest.param(
            Position(0, -1767766.952966369, -1767766.952966369),
            Velocity(16703.901013, 0, 0),
            id="elliptical inclined, arg_pe > 180 deg",
        ),
        # Regression test for https://github.com/RazerM/orbital/issues/23.
        pytest.param(
            Position(-6478150, 0, 1200000),
            Velocity(0, -7844.111438052, 0),
            id="elliptical inclined, at periapsis",
        ),
    ],
)
def test_from_state_vector_roundtrips(r, v):
    # Simple round-trip tests for a lot of edge cases in
    # utilities.elements_from_state_vector. Just confirm that r and v come
    # back relatively unchanged for all of these inputs (without
    # hand-verifying all the elements).
    orbit = KeplerianElements.from_state_vector(r, v, body=earth)
    assert orbit.r == approx(r, abs=1.5e-4), str(orbit)
    assert orbit.v == approx(v, abs=1.5e-4), str(orbit)


def test_from_tle():
    # Sample TLE from Wikipedia:
    # https://en.wikipedia.org/wiki/Two-line_element_set
    # ISS (ZARYA)
    LINE1 = "1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927"
    LINE2 = "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537"
    orbit = KeplerianElements.from_tle(LINE1, LINE2, body=earth)
    assert orbit.t == approx(0)
    assert_time_equal(orbit.ref_epoch, time.Time("2008-09-20 12:25:40.0"))
    # The TLE's epoch, 0.51782528 of the way through the day, is in UTC.
    epoch = time.Time("2008-09-20 12:25:40.104192", scale="utc")
    assert (orbit.ref_epoch - epoch).sec == approx(0.0, abs=1e-5)

    # These values for r and v were computed by SGP4. Internally, from_tle
    # uses these state vectors as an intermediate step, so verify that the
    # resulting r and v values match.
    R = Position(4083902.4635207, -993631.9996058, 5243603.6653708)
    V = Velocity(2512.8372952, 7259.888525, -583.7785365)
    assert orbit.r == approx(R, abs=1e-7)
    assert orbit.v == approx(V, abs=1e-7)

    # See https://github.com/RazerM/orbital/issues/43.
    # Osculating elements from SGP4 at epoch differ from the TLE's mean
    # elements in trailing comments (a from mean motion n in rev/day as
    # (earth.mu / (n * tau / 86400) ** 2) ** (1 / 3)).
    assert orbit.a == approx(6725547.816501163)  # 6730960.68
    assert orbit.e == approx(0.0008330)  # 0.0006703
    assert orbit.i == approx(radians(51.621653))  # 51.6416
    assert orbit.raan == approx(radians(247.45773))  # 247.4627
    # In this nearly circular orbit, osculating arg_pe and M0 shift by ~18°
    # in opposite directions from the TLE values, so their sum barely changes.
    assert orbit.arg_pe == approx(radians(112.50348))  # 130.5360
    assert orbit.M0 == approx(radians(343.056983))  # 325.0288


def test_from_tle_decayed():
    # The TLE of the ISS, but with 19 orbits per day.
    LINE1 = "1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927"
    LINE2 = "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 19.00000000563537"
    with pytest.raises(ValueError, match="satellite has decayed"):
        KeplerianElements.from_tle(LINE1, LINE2, body=earth)


@pytest.mark.parametrize(
    ("epoch", "t"),
    [
        pytest.param("2000-01-01 12:03:00", 180, id="after ref_epoch"),
        pytest.param("2000-01-01 11:57:00", -180, id="before ref_epoch"),
        pytest.param("2000-01-02 12:00:00", 86400, id="several orbits"),
        pytest.param("2006-01-01 12:00:00", 2192 * 86400 + 1, id="leap second"),
    ],
)
def test_set_epoch(epoch, t):
    RADIUS = 10000000.0
    orbit = KeplerianElements(
        a=RADIUS, e=0.0, i=0.0, raan=0.0, arg_pe=0.0, M0=0.0, body=earth
    )
    assert_time_equal(orbit.epoch, time.Time("2000-01-01 12:00:00"))
    orbit.epoch = time.Time(epoch)
    assert (orbit.epoch - time.Time(epoch)).sec == approx(0.0, abs=1e-5)
    assert orbit.t == approx(t, rel=1e-9)
    assert orbit.M == approx((t * orbit.n) % tau)


@pytest.mark.parametrize(("value", "anomaly"), [(495, 135), (-45, 315)])
def test_set_M(value, anomaly):
    orbit = KeplerianElements(a=10000000.0, body=earth)
    with pytest.warns(OrbitalWarning, match="does not set time"):
        orbit.M = radians(value)
    # For a circular orbit, all three anomalies are the same.
    assert orbit.M == approx(radians(anomaly))
    assert orbit.E == approx(radians(anomaly))
    assert orbit.f == approx(radians(anomaly))
    assert orbit.t == approx(0.0)


@pytest.mark.parametrize(
    ("value", "M", "E", "f"),
    [
        (125.140095, 90, 125.140095, 157.802569),
        # Test values outside the range (0, tau].
        # Regression test for https://github.com/RazerM/orbital/issues/37.
        (485.140095, 90, 125.140095, 157.802569),
        (-180, 180, 180, 180),
    ],
)
def test_set_E(value, M, E, f):
    orbit = KeplerianElements(a=10000000.0, e=0.75, body=earth)
    with pytest.warns(OrbitalWarning, match="does not set time"):
        orbit.E = radians(value)
    assert orbit.M == approx(radians(M))
    assert orbit.E == approx(radians(E))
    assert orbit.f == approx(radians(f))
    assert orbit.t == approx(0.0)


@pytest.mark.parametrize(
    ("value", "M", "E", "f"),
    [
        (157.802569, 90, 125.140095, 157.802569),
        # Test values outside the range (0, tau].
        (517.802569, 90, 125.140095, 157.802569),
        (-180, 180, 180, 180),
    ],
)
def test_set_f(value, M, E, f):
    orbit = KeplerianElements(a=10000000.0, e=0.75, body=earth)
    with pytest.warns(OrbitalWarning, match="does not set time"):
        orbit.f = radians(value)
    assert orbit.M == approx(radians(M))
    assert orbit.E == approx(radians(E))
    assert orbit.f == approx(radians(f))
    assert orbit.t == approx(0.0)


def test_set_a():
    orbit = KeplerianElements(
        a=10000000.0, e=0.0, i=0.0, raan=0.0, arg_pe=0.0, M0=radians(45), body=earth
    )
    orbit.t = orbit.T * 0.125  # Another 45 degrees.
    assert orbit.M == approx(radians(90))
    orbit.a = 5000000.0
    assert orbit.a == approx(5000000.0)
    # M should be preserved.
    assert orbit.M == approx(radians(90))
    # Advancing by one period recomputes M from M0.
    orbit.t += orbit.T
    assert orbit.M == approx(radians(90))


def test_set_v():
    # Start with a circular trajectory.
    RADIUS = 2500000.0
    R = Position(RADIUS, 0, 0)
    V = Velocity(0, sqrt(earth.mu / RADIUS), 0)
    orbit = KeplerianElements(
        a=RADIUS, e=0.0, i=0.0, raan=0.0, arg_pe=0.0, M0=0.0, body=earth
    )
    assert orbit.r == approx(R)
    assert orbit.v == approx(V)

    # Elliptical trajectory.
    # Increase the velocity at the periapsis, which should grow the apoapsis
    # and make an elliptical orbit. The r and periapsis should remain the
    # same.
    V = Velocity(0, 16703.901013, 0)
    orbit.v = V
    assert orbit.r == approx(R)
    assert orbit.v == approx(V)
    assert orbit.pericenter_radius == approx(RADIUS)
    assert orbit.a == approx(10000000, abs=5e-3)
    assert orbit.e == approx(0.75)
    assert orbit.i == approx(0.0)
    assert orbit.raan == approx(0.0)
    assert orbit.arg_pe == approx(0.0)
    assert orbit.M0 == approx(0.0)


def test_set_v_arg_pe_gt_180():
    # Test the same concept as
    # test_from_state_vector_elliptical_arg_pe_gt_180 but with the v setter
    # instead of from_state_vector.
    # Regression test for https://github.com/RazerM/orbital/issues/39.
    # Elliptical orbit, at periapsis, with arg_pe = 90°.
    orbit = KeplerianElements(
        a=10000000.0,
        e=0.75,
        i=0.0,
        raan=0.0,
        arg_pe=radians(90),
        M0=0.0,
        body=earth,
    )
    R = Position(0, 2500000, 0)
    assert orbit.r == approx(R)
    assert orbit.v == approx(Velocity(-16703.9010129, 0, 0))

    # Reduce velocity to switch around the apoapsis and periapsis, so
    # arg_pe = 270°.
    V = Velocity(-10000, 0, 0)

    orbit.v = V
    assert orbit.r == approx(R)
    assert orbit.v == approx(V)
    # arg_pe should have rotated around 180°, and M0 to match (so r is in
    # the same spot as it was before).
    assert orbit.arg_pe == approx(radians(270.0))
    assert orbit.M0 == approx(radians(180.0))


def test_set_v_plane_change():
    # Slowing down and turning 30° a quarter of the way around an equatorial
    # orbit makes this point the ascending node and apoapsis.
    RADIUS = 10000000.0
    SPEED = 0.9 * sqrt(earth.mu / RADIUS)
    R = Position(0, RADIUS, 0)
    V = Velocity(-SPEED * cos(radians(30)), 0, SPEED * sin(radians(30)))
    orbit = KeplerianElements(a=RADIUS, body=earth)
    orbit.t = orbit.T * 0.25

    with warnings.catch_warnings(action="error"):
        orbit.v = V
    assert orbit.r == approx(R)
    assert orbit.v == approx(V)
    assert orbit.e == approx(0.19)
    assert orbit.i == approx(radians(30))
    assert orbit.raan == approx(radians(90))
    assert orbit.arg_pe == approx(radians(180))
    assert orbit.M == approx(radians(180))

    # Advancing by one period recomputes M from M0.
    orbit.t += orbit.T
    assert orbit.r == approx(R, abs=1.5e-4)
    assert orbit.v == approx(V)


def test_set_v_hyperbolic():
    RADIUS = 10000000.0
    R = Position(RADIUS, 0, 0)
    V = Velocity(0, sqrt(earth.mu / RADIUS), 0)
    orbit = KeplerianElements(
        a=RADIUS, e=0.0, i=0.0, raan=0.0, arg_pe=0.0, M0=0.0, body=earth
    )

    # Faster than escape velocity.
    with pytest.raises(ValueError, match="circular or elliptical"):
        orbit.v = Velocity(0, 10000, 0)
    # The orbit does not change.
    assert orbit.r == approx(R)
    assert orbit.v == approx(V)


def test_set_v_large_orbit():
    # Earth's orbit around the Sun, where rounding errors in the position
    # are larger than for an orbit around a planet.
    sun = Body(
        mass=sun_mass,
        mu=solar_mass_parameter,
        mean_radius=695700 * kilo,
        equatorial_radius=695700 * kilo,
        polar_radius=695700 * kilo,
    )
    orbit = KeplerianElements(
        a=149598023 * kilo,
        e=0.0167086,
        i=radians(7.155),
        raan=radians(348.73936),
        arg_pe=radians(114.20783),
        M0=radians(200),
        body=sun,
    )
    R = orbit.r
    V = orbit.v * 1.01

    orbit.v = V
    assert orbit.r == pytest.approx(R, rel=1e-12)
    assert orbit.v == pytest.approx(V, rel=1e-12)


def test_set_n():
    # Circular trajectory.
    RADIUS = 10000000.0
    orbit = KeplerianElements(
        a=RADIUS, e=0.0, i=0.0, raan=0.0, arg_pe=0.0, M0=0.0, body=earth
    )
    NEW_N = sqrt(earth.mu / 5000000.0**3)
    orbit.n = NEW_N
    assert orbit.n == approx(NEW_N, abs=1e-15)
    assert orbit.T == approx(tau / NEW_N)
    assert orbit.a == approx(5000000.0)


def test_set_T():
    # Circular trajectory.
    RADIUS = 10000000.0
    orbit = KeplerianElements(
        a=RADIUS, e=0.0, i=0.0, raan=0.0, arg_pe=0.0, M0=0.0, body=earth
    )
    NEW_T = tau * sqrt(5000000.0**3 / earth.mu)
    orbit.T = NEW_T
    assert orbit.n == approx(tau / NEW_T, abs=1e-15)
    assert orbit.T == approx(NEW_T)
    assert orbit.a == approx(5000000.0)
