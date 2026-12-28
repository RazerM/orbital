from functools import partial
from math import floor

import pytest
from numpy import cos, radians, sin, sqrt
from numpy.linalg import norm
from scipy.constants import kilo, mega, pi

from orbital import KeplerianElements, Maneuver, earth
from orbital.maneuver import (
    ChangeApocenterBy,
    ChangeInclinationBy,
    ChangePericenterBy,
    Circularise,
    ImpulseOperation,
    PropagateAnomalyBy,
    PropagateAnomalyTo,
    SetApocenterAltitudeTo,
    SetApocenterRadiusTo,
    SetInclinationTo,
    SetPericenterAltitudeTo,
    SetPericenterHere,
    SetPericenterRadiusTo,
    TimeOperation,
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


class CoastQuarterOrbit(TimeOperation):
    def time_delta(self, orbit):
        return orbit.T / 4


class SpeedUp(ImpulseOperation):
    def velocity_delta(self, orbit):
        return 100 * orbit.V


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


@pytest.mark.parametrize(
    ("operation", "M", "apocenter_radius", "pericenter_radius"),
    [
        pytest.param(
            SetApocenterRadiusTo(7 * mega),
            0,
            8 * mega,
            7 * mega,
            id="apocenter-radius",
        ),
        pytest.param(
            SetApocenterAltitudeTo(7 * mega - earth.mean_radius),
            0,
            8 * mega,
            7 * mega,
            id="apocenter-altitude",
        ),
        pytest.param(
            ChangeApocenterBy(-5 * mega),
            0,
            8 * mega,
            7 * mega,
            id="apocenter-change",
        ),
        pytest.param(
            SetPericenterRadiusTo(14 * mega),
            pi,
            14 * mega,
            12 * mega,
            id="pericenter-radius",
        ),
        pytest.param(
            SetPericenterAltitudeTo(14 * mega - earth.mean_radius),
            pi,
            14 * mega,
            12 * mega,
            id="pericenter-altitude",
        ),
        pytest.param(
            ChangePericenterBy(6 * mega),
            pi,
            14 * mega,
            12 * mega,
            id="pericenter-change",
        ),
    ],
)
def test_swap_apsides(burn, operation, M, apocenter_radius, pericenter_radius):
    orbit = KeplerianElements.with_apside_radii(
        8 * mega, 12 * mega, arg_pe=radians(60), body=earth
    )
    orbit.propagate_anomaly_to(M=M)
    old_position = orbit.r
    burn(orbit, operation)
    assert orbit.r == approx(old_position)
    assert orbit.apocenter_radius == approx(apocenter_radius)
    assert orbit.pericenter_radius == approx(pericenter_radius)
    assert orbit.arg_pe == approx(radians(240))


@pytest.mark.parametrize(
    ("raise_pericenter", "M", "radius"),
    [
        pytest.param(True, pi, 12 * mega, id="apocenter"),
        pytest.param(False, 0, 8 * mega, id="pericenter"),
        pytest.param(None, pi, 12 * mega, id="default-at-apocenter"),
        pytest.param(None, 0, 8 * mega, id="default-at-pericenter"),
    ],
)
def test_circularise(burn, raise_pericenter, M, radius):
    orbit = KeplerianElements.with_apside_radii(
        8 * mega, 12 * mega, arg_pe=radians(60), body=earth
    )
    orbit.propagate_anomaly_to(M=M)
    old_position = orbit.r
    burn(orbit, Circularise(raise_pericenter=raise_pericenter))
    assert orbit.r == approx(old_position)
    assert orbit.a == approx(radius)
    assert orbit.e == approx(0)


@pytest.mark.filterwarnings("error::orbital.utilities.OrbitalWarning")
@pytest.mark.parametrize(
    "f",
    [
        pytest.param(radians(300), id="ascending-node"),
        pytest.param(radians(120), id="descending-node"),
    ],
)
@pytest.mark.parametrize(
    "operation",
    [
        pytest.param(SetInclinationTo(radians(50)), id="set"),
        pytest.param(ChangeInclinationBy(radians(20)), id="change"),
    ],
)
def test_change_inclination(burn, operation, f):
    orbit = KeplerianElements(
        a=10 * mega,
        e=0.2,
        i=radians(30),
        raan=radians(40),
        arg_pe=radians(60),
        body=earth,
    )
    # At the ascending and descending nodes, true anomaly is -arg_pe and pi - arg_pe.
    orbit.propagate_anomaly_to(f=f)
    old_position = orbit.r
    old_speed = norm(orbit.v)
    burn(orbit, operation)
    assert orbit.r == approx(old_position)
    assert norm(orbit.v) == approx(old_speed)
    assert orbit.a == approx(10 * mega)
    assert orbit.e == approx(0.2)
    assert orbit.i == approx(radians(50))
    assert orbit.raan == approx(radians(40))
    assert orbit.arg_pe == approx(radians(60))


@pytest.mark.parametrize(
    ("operation", "burn_radius", "direction", "new_a"),
    [
        pytest.param(
            SetApocenterRadiusTo(14 * mega),
            8 * mega,
            1,
            11 * mega,
            id="apocenter-radius",
        ),
        pytest.param(
            SetApocenterAltitudeTo(14 * mega - earth.mean_radius),
            8 * mega,
            1,
            11 * mega,
            id="apocenter-altitude",
        ),
        pytest.param(
            ChangeApocenterBy(2 * mega),
            8 * mega,
            1,
            11 * mega,
            id="apocenter-change",
        ),
        pytest.param(
            SetPericenterRadiusTo(10 * mega),
            12 * mega,
            -1,
            11 * mega,
            id="pericenter-radius",
        ),
        pytest.param(
            SetPericenterAltitudeTo(10 * mega - earth.mean_radius),
            12 * mega,
            -1,
            11 * mega,
            id="pericenter-altitude",
        ),
        pytest.param(
            ChangePericenterBy(2 * mega),
            12 * mega,
            -1,
            11 * mega,
            id="pericenter-change",
        ),
        pytest.param(
            Circularise(),
            12 * mega,
            -1,
            12 * mega,
            id="circularise-apocenter",
        ),
        pytest.param(
            Circularise(raise_pericenter=False),
            8 * mega,
            1,
            8 * mega,
            id="circularise-pericenter",
        ),
    ],
)
def test_velocity_delta_before_reaching_apsis(operation, burn_radius, direction, new_a):
    orbit = KeplerianElements.with_apside_radii(8 * mega, 12 * mega, M0=1, body=earth)
    old_position = orbit.r
    velocity_delta = operation.velocity_delta(orbit)

    # The vis-viva equation gives the speeds at the burn apsis, where motion
    # is along +y (periapsis) or -y (apoapsis).
    old_speed = sqrt(earth.mu * (2 / burn_radius - 1 / (10 * mega)))
    new_speed = sqrt(earth.mu * (2 / burn_radius - 1 / new_a))
    assert velocity_delta == approx(Velocity(0, direction * (new_speed - old_speed), 0))

    assert orbit.t == 0
    assert orbit.r == approx(old_position)
    assert orbit.body is earth


@pytest.mark.parametrize(
    "operation",
    [
        pytest.param(SetInclinationTo(radians(50)), id="set"),
        pytest.param(ChangeInclinationBy(radians(20)), id="change"),
    ],
)
def test_velocity_delta_before_reaching_ascending_node(operation):
    orbit = KeplerianElements(
        a=10 * mega, e=0.2, i=radians(30), arg_pe=radians(60), M0=1, body=earth
    )
    velocity_delta = operation.velocity_delta(orbit)
    assert orbit.t == 0

    orbit.propagate_anomaly_to(f=radians(300))
    old_velocity = orbit.v
    orbit.apply_maneuver(operation)
    assert velocity_delta == approx(orbit.v - old_velocity)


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


@pytest.mark.parametrize("start", [0, 1, 6])
@pytest.mark.parametrize("destination", [-1, 2, 5 * pi, -20])
@pytest.mark.parametrize("anomaly", ["M", "E", "f"])
def test_propagation_to_anomaly_of_eccentric_orbit(start, destination, anomaly):
    orbit = KeplerianElements(a=20 * mega, e=0.5, body=earth)
    orbit.propagate_anomaly_to(**{anomaly: start})
    old_time = orbit.t
    orbit.propagate_anomaly_to(**{anomaly: destination})
    assert sin((getattr(orbit, anomaly) - destination) / 2) == approx(0)
    assert 0 < orbit.t - old_time < orbit.T


@pytest.mark.parametrize("M0", [radians(20), radians(380), radians(-340)])
@pytest.mark.parametrize("destination", [radians(20), radians(380), radians(-340)])
def test_propagation_to_current_position(M0, destination):
    orbit = KeplerianElements(a=20 * mega, e=0.5, M0=M0, body=earth)
    orbit.propagate_anomaly_to(M=destination)
    assert orbit.t == approx(0)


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


@pytest.mark.parametrize("operation_class", [PropagateAnomalyTo, PropagateAnomalyBy])
@pytest.mark.parametrize(
    ("anomalies", "exception", "message"),
    [
        pytest.param({}, TypeError, "Required argument missing", id="missing"),
        pytest.param({"m": 1}, TypeError, "Invalid kwargs: m", id="unknown"),
        pytest.param(
            {"M": 1, "E": 1}, ValueError, "Only one anomaly parameter", id="multiple"
        ),
    ],
)
def test_propagation_invalid_anomalies(operation_class, anomalies, exception, message):
    with pytest.raises(exception, match=message):
        operation_class(**anomalies)


@pytest.mark.parametrize("operation_class", [PropagateAnomalyTo, PropagateAnomalyBy])
def test_propagation_unused_anomalies_are_none(operation_class):
    orbit = KeplerianElements(a=20 * mega, e=0.5, body=earth)
    orbit.apply_maneuver(operation_class(M=None, E=1, f=None))
    assert orbit.E == approx(1)


def test_set_pericenter_here(leo):
    leo.propagate_anomaly_to(M=radians(135))
    old_position = leo.r
    old_time = leo.t
    set_pericenter = SetPericenterHere()
    leo.apply_maneuver(set_pericenter)
    assert leo.r == approx(old_position)
    assert leo.t == approx(old_time)


@pytest.mark.parametrize(("M", "new_arg_pe"), [(135, 195), (330, 30)])
def test_set_pericenter_here_with_arg_pe(M, new_arg_pe):
    orbit = KeplerianElements(
        a=7 * mega, i=radians(28.5), arg_pe=radians(60), body=earth
    )
    orbit.propagate_anomaly_to(M=radians(M))
    old_position = orbit.r
    orbit.apply_maneuver(SetPericenterHere())
    assert orbit.arg_pe == approx(radians(new_arg_pe))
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


@pytest.mark.parametrize(
    ("maneuver", "orbits", "apocenter_radius", "pericenter_radius"),
    [
        pytest.param(
            Maneuver.set_apocenter_radius_to(14 * mega),
            0.75,
            14 * mega,
            8 * mega,
            id="apocenter-radius",
        ),
        pytest.param(
            Maneuver.set_apocenter_altitude_to(14 * mega - earth.mean_radius),
            0.75,
            14 * mega,
            8 * mega,
            id="apocenter-altitude",
        ),
        pytest.param(
            Maneuver.change_apocenter_by(2 * mega),
            0.75,
            14 * mega,
            8 * mega,
            id="apocenter-change",
        ),
        pytest.param(
            Maneuver.set_pericenter_radius_to(10 * mega),
            0.25,
            12 * mega,
            10 * mega,
            id="pericenter-radius",
        ),
        pytest.param(
            Maneuver.set_pericenter_altitude_to(10 * mega - earth.mean_radius),
            0.25,
            12 * mega,
            10 * mega,
            id="pericenter-altitude",
        ),
        pytest.param(
            Maneuver.change_pericenter_by(2 * mega),
            0.25,
            12 * mega,
            10 * mega,
            id="pericenter-change",
        ),
    ],
)
def test_apsis_maneuvers(maneuver, orbits, apocenter_radius, pericenter_radius):
    orbit = KeplerianElements.with_apside_radii(
        8 * mega, 12 * mega, M0=radians(90), body=earth
    )
    old_period = orbit.T
    orbit.apply_maneuver(maneuver)
    assert orbit.t == approx(orbits * old_period)
    assert orbit.apocenter_radius == approx(apocenter_radius)
    assert orbit.pericenter_radius == approx(pericenter_radius)


@pytest.mark.filterwarnings("error::orbital.utilities.OrbitalWarning")
@pytest.mark.parametrize(
    ("maneuver", "radius"),
    [
        pytest.param(
            Maneuver.hohmann_transfer_to_radius(14 * mega),
            14 * mega,
            id="higher-radius",
        ),
        pytest.param(
            Maneuver.hohmann_transfer_to_altitude(14 * mega - earth.mean_radius),
            14 * mega,
            id="higher-altitude",
        ),
        pytest.param(
            Maneuver.hohmann_transfer_to_radius(7 * mega),
            7 * mega,
            id="lower-radius",
        ),
        pytest.param(
            Maneuver.hohmann_transfer_to_altitude(7 * mega - earth.mean_radius),
            7 * mega,
            id="lower-altitude",
        ),
    ],
)
def test_hohmann_transfer(maneuver, radius):
    orbit = KeplerianElements(
        a=10 * mega,
        i=radians(28.5),
        raan=radians(40),
        arg_pe=radians(60),
        M0=radians(45),
        body=earth,
    )
    old_position = orbit.r
    orbit.apply_maneuver(maneuver)
    assert orbit.a == approx(radius)
    assert orbit.e == approx(0)
    assert orbit.i == approx(radians(28.5))
    assert orbit.raan == approx(radians(40))

    # The transfer is half of an orbit between the two radii.
    assert orbit.t == approx(pi * sqrt(((10 * mega + radius) / 2) ** 3 / earth.mu))
    assert orbit.r == approx(-radius / (10 * mega) * old_position)


@pytest.mark.parametrize(
    "maneuver",
    [
        pytest.param(Maneuver.set_inclination_to(radians(50)), id="set"),
        pytest.param(Maneuver.change_inclination_by(radians(20)), id="change"),
    ],
)
def test_inclination_maneuvers(maneuver):
    orbit = KeplerianElements(
        a=10 * mega,
        e=0.2,
        i=radians(30),
        raan=radians(40),
        arg_pe=radians(60),
        M0=radians(180),
        body=earth,
    )
    orbit.apply_maneuver(maneuver)
    assert orbit.i == approx(radians(50))
    assert orbit.t < orbit.T / 2

    # The burn is at the ascending node, where the true anomaly is -arg_pe.
    radius = 10 * mega * (1 - 0.2**2) / (1 + 0.2 * cos(radians(60)))
    assert orbit.r == approx(
        Position(radius * cos(radians(40)), radius * sin(radians(40)), 0)
    )
    assert orbit.v.z > 0


@pytest.mark.parametrize(
    "maneuver",
    [
        pytest.param(Maneuver.set_inclination_to(radians(50)), id="set"),
        pytest.param(Maneuver.change_inclination_by(radians(20)), id="change"),
    ],
)
def test_change_inclination_at_ascending_node(maneuver):
    orbit = KeplerianElements(a=10 * mega, i=radians(30), body=earth)
    orbit.apply_maneuver(maneuver)
    assert orbit.i == approx(radians(50))
    assert orbit.t == approx(0)


def test_user_defined_operations(leo):
    speed = sqrt(earth.mu / leo.a)
    leo.apply_maneuver(Maneuver([CoastQuarterOrbit(), SpeedUp()]))
    assert leo.r == approx(Position(0, earth.mean_radius + 200 * kilo, 0))
    assert leo.v == approx(Velocity(-speed - 100, 0, 0))


def test_iterate_maneuver(leo):
    speed = sqrt(earth.mu / leo.a)
    coast = CoastQuarterOrbit()
    speed_up = SpeedUp()
    steps = leo.apply_maneuver(Maneuver([coast, speed_up]), iter=True)

    # Each step yields the orbit before applying its operation.
    orbit, operation = next(steps)
    assert orbit is leo
    assert operation is coast
    assert leo.v == approx(Velocity(0, speed, 0))

    orbit, operation = next(steps)
    assert orbit is leo
    assert operation is speed_up
    assert leo.v == approx(Velocity(-speed, 0, 0))

    assert next(steps, None) is None
    assert leo.v == approx(Velocity(-speed - 100, 0, 0))


def test_iterate_maneuver_copy():
    orbit = KeplerianElements(a=7 * mega, i=radians(30), arg_pe=radians(90), body=earth)
    maneuver = Maneuver.set_inclination_to(radians(50))
    first_step, second_step = orbit.apply_maneuver(maneuver, iter=True, copy=True)
    assert orbit.i == approx(radians(50))

    first_orbit, operation = first_step
    assert isinstance(operation, PropagateAnomalyTo)
    assert first_orbit.t == 0
    assert first_orbit.i == approx(radians(30))

    second_orbit, operation = second_step
    assert isinstance(operation, SetInclinationTo)
    assert second_orbit.t == approx(orbit.T * 0.75)
    assert second_orbit.i == approx(radians(30))


def test_apply_maneuver_copy_without_iter(leo):
    with pytest.raises(ValueError, match="copy can only be True if iter=True"):
        leo.apply_maneuver(Circularise(), copy=True)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        pytest.param(
            PropagateAnomalyTo(M=1), ChangeApocenterBy(5), id="operation-operation"
        ),
        pytest.param(
            PropagateAnomalyTo(M=1),
            Maneuver([ChangeApocenterBy(5)]),
            id="operation-maneuver",
        ),
        pytest.param(
            Maneuver([PropagateAnomalyTo(M=1)]),
            ChangeApocenterBy(5),
            id="maneuver-operation",
        ),
        pytest.param(
            Maneuver([PropagateAnomalyTo(M=1)]),
            Maneuver([ChangeApocenterBy(5)]),
            id="maneuver-maneuver",
        ),
    ],
)
def test_add(first, second):
    old_first = repr(first)
    old_second = repr(second)
    maneuver = first + second
    assert repr(maneuver) == (
        "Maneuver([PropagateAnomalyTo(M=1), ChangeApocenterBy(5)])"
    )
    assert repr(first) == old_first
    assert repr(second) == old_second


@pytest.mark.parametrize(
    ("first", "second"),
    [
        pytest.param(Circularise(), 1, id="operation-number"),
        pytest.param(1, Circularise(), id="number-operation"),
        pytest.param(Maneuver([Circularise()]), 1, id="maneuver-number"),
        pytest.param(1, Maneuver([Circularise()]), id="number-maneuver"),
    ],
)
def test_add_unsupported_type(first, second):
    with pytest.raises(TypeError, match="unsupported operand"):
        _ = first + second


@pytest.mark.parametrize(
    ("operation", "expected"),
    [
        (SetApocenterRadiusTo(7000000), "SetApocenterRadiusTo(7000000)"),
        (SetApocenterAltitudeTo(200000), "SetApocenterAltitudeTo(200000)"),
        (ChangeApocenterBy(-5000), "ChangeApocenterBy(-5000)"),
        (SetPericenterRadiusTo(7000000), "SetPericenterRadiusTo(7000000)"),
        (SetPericenterAltitudeTo(200000), "SetPericenterAltitudeTo(200000)"),
        (ChangePericenterBy(-5000), "ChangePericenterBy(-5000)"),
        (SetInclinationTo(0.5), "SetInclinationTo(0.5)"),
        (ChangeInclinationBy(0.5), "ChangeInclinationBy(0.5)"),
        (PropagateAnomalyTo(f=1), "PropagateAnomalyTo(f=1)"),
        (PropagateAnomalyBy(E=1), "PropagateAnomalyBy(E=1)"),
        (Circularise(), "Circularise(raise_pericenter=None)"),
        (SetPericenterHere(), "SetPericenterHere()"),
    ],
)
def test_repr(operation, expected):
    assert repr(operation) == expected
