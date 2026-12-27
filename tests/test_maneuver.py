from functools import partial
from math import floor

import pytest
from numpy import radians, sin
from scipy.constants import kilo, mega, pi

from orbital import KeplerianElements, Maneuver, earth
from orbital.maneuver import (
    ChangeApocenterBy,
    ChangePericenterBy,
    SetApocenterAltitudeTo,
    SetApocenterRadiusTo,
    SetPericenterAltitudeTo,
    SetPericenterHere,
    SetPericenterRadiusTo,
)
from orbital.utilities import Position, Velocity

# The default relative tolerance of 1e-6 is about 10 m for positions.
approx = partial(pytest.approx, abs=5e-8)


@pytest.fixture
def leo():
    return KeplerianElements.with_altitude(200 * kilo, body=earth)


def apply_maneuver(orbit, operation):
    orbit.apply_maneuver(operation)


def add_velocity_delta(orbit, operation):
    orbit.v += operation.velocity_delta(orbit)


@pytest.fixture(params=[apply_maneuver, add_velocity_delta])
def burn(request):
    """Each way to apply an impulsive operation; both should agree."""
    return request.param


@pytest.mark.parametrize(
    ("set_apocenter", "set_pericenter", "apocenter_radius", "pericenter_radius"),
    [
        pytest.param(
            SetApocenterRadiusTo(7 * mega),
            SetPericenterRadiusTo(6.8 * mega),
            7 * mega,
            6.8 * mega,
            id="radius",
        ),
        pytest.param(
            SetApocenterAltitudeTo(1000 * kilo),
            SetPericenterAltitudeTo(150 * kilo),
            earth.mean_radius + 1000 * kilo,
            earth.mean_radius + 150 * kilo,
            id="altitude",
        ),
        pytest.param(
            ChangeApocenterBy(20 * kilo),
            ChangePericenterBy(-20 * kilo),
            earth.mean_radius + 220 * kilo,
            earth.mean_radius + 180 * kilo,
            id="change",
        ),
    ],
)
def test_set_apsides(
    leo, burn, set_apocenter, set_pericenter, apocenter_radius, pericenter_radius
):
    leo.propagate_anomaly_to(M=0)
    burn(leo, set_apocenter)
    assert leo.apocenter_radius == approx(apocenter_radius)
    assert leo.e > 0

    leo.propagate_anomaly_to(M=pi)
    burn(leo, set_pericenter)
    assert leo.pericenter_radius == approx(pericenter_radius)
    assert leo.apocenter_radius == approx(apocenter_radius)


def test_propagation(leo):
    leo.propagate_anomaly_by(M=4 * pi)
    assert leo.t == leo.T * 2
    leo.propagate_anomaly_by(f=4 * pi)
    assert leo.t == leo.T * 4
    leo.propagate_anomaly_by(E=4 * pi)
    assert leo.t == leo.T * 6

    leo.propagate_anomaly_to(M=pi)
    assert leo.t == approx(leo.T * 6.5)
    leo.propagate_anomaly_to(f=2 * pi)
    assert leo.t == approx(leo.T * 7)
    leo.propagate_anomaly_to(E=pi)
    assert leo.t == approx(leo.T * 7.5)


@pytest.mark.parametrize("start", [0, 1, pi, 5])
@pytest.mark.parametrize("delta", [0, 1, 4, 2 * pi + 1, -1])
@pytest.mark.parametrize("anomaly", ["M", "E", "f"])
def test_propagation_by_anomaly_of_eccentric_orbit(start, delta, anomaly):
    orbit = KeplerianElements(a=20 * mega, e=0.5, body=earth)
    orbit.propagate_anomaly_to(**{anomaly: start})
    old_time = orbit.t
    orbit.propagate_anomaly_by(**{anomaly: delta})
    change = getattr(orbit, anomaly) - start - delta
    assert sin(change / 2) == approx(0)

    # Check that the elapsed time includes the right number of whole orbits.
    orbits = (orbit.t - old_time) / orbit.T
    assert floor(orbits) == floor(delta / (2 * pi))


def test_set_pericenter_here(leo):
    leo.propagate_anomaly_to(M=radians(135))
    old_position = leo.r
    old_time = leo.t
    set_pericenter = SetPericenterHere()
    leo.apply_maneuver(set_pericenter)
    assert leo.r == approx(old_position)
    assert leo.t == approx(old_time)


def test_set_pericenter_here_with_arg_pe():
    orbit = KeplerianElements(
        a=7 * mega, i=radians(28.5), arg_pe=radians(60), body=earth
    )
    orbit.propagate_anomaly_to(M=radians(135))
    old_position = orbit.r
    orbit.apply_maneuver(SetPericenterHere())
    assert orbit.arg_pe == approx(radians(195))
    assert orbit.r == approx(old_position)

    # Advancing by one period recomputes M from M0 and must return here.
    orbit.t += orbit.T
    assert orbit.r == approx(old_position)


def test_change_apocenter_inclined():
    # The burn is at periapsis, where rounding errors in the true anomaly
    # could move the orbit enough for setting the velocity to fail.
    orbit = KeplerianElements(
        a=7 * mega, e=0.01, i=radians(28.5), arg_pe=radians(60), body=earth
    )
    old_apocenter_radius = orbit.apocenter_radius
    old_pericenter_radius = orbit.pericenter_radius

    orbit.apply_maneuver(Maneuver.change_apocenter_by(100 * kilo))
    assert orbit.apocenter_radius == approx(old_apocenter_radius + 100 * kilo)
    assert orbit.pericenter_radius == approx(old_pericenter_radius)
    assert orbit.i == approx(radians(28.5))
    assert orbit.arg_pe == approx(radians(60))


@pytest.mark.parametrize(
    ("r", "v", "maneuver"),
    [
        pytest.param(
            Position(4000000, 7000000, 0),
            Velocity(-8050, 4600, 0),
            Maneuver.change_apocenter_by(100 * kilo),
            id="periapsis",
        ),
        pytest.param(
            Position(5000000, 6000000, 0),
            Velocity(-5400, 4500, 0),
            Maneuver.change_pericenter_by(100 * kilo),
            id="apoapsis",
        ),
    ],
)
def test_change_apsides_at_apsides(r, v, maneuver):
    # The burn is at the current position, but a rounding error in the true
    # anomaly can put that slightly behind the orbit.
    orbit = KeplerianElements.from_state_vector(r, v, body=earth)
    orbit.apply_maneuver(maneuver)
    assert orbit.t == approx(0.0)
