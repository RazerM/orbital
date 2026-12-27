from math import fmod, inf, isnan, nan, pi, radians, sqrt, tau

import numpy as np
import pytest

from orbital import KeplerianElements, earth, utilities
from orbital.utilities import Anomaly, Position, Velocity, mod, positive_angle


# These test cases are taken and modified from Python's fmod test cases.
@pytest.mark.parametrize(
    ("x", "y", "expected"),
    [
        (1.0, 0.0, 1.0),
        (3.0, inf, 3.0),
        (-3.0, inf, -3.0),
        (3.0, -inf, 3.0),
        (-3.0, -inf, -3.0),
        (0.0, 3.0, 0.0),
        (0.0, -inf, 0.0),
    ],
)
def test_mod(x, y, expected):
    assert mod(x, y) == expected


@pytest.mark.parametrize(("x", "y"), [(nan, 1.0), (1.0, nan), (nan, nan)])
def test_mod_nan(x, y):
    assert isnan(mod(x, y))


@pytest.mark.parametrize(("x", "y"), [(inf, 1.0), (-inf, 1.0), (inf, 0.0)])
def test_mod_infinite_x(x, y):
    with pytest.raises(ValueError, match="math domain error"):
        mod(x, y)


@pytest.mark.parametrize(
    ("angle", "expected"),
    [
        (0.0, 0.0),
        (1.0, 1.0),
        (-1.0, tau - 1.0),
        (tau, 0.0),
        # Rounding errors do not wrap around.
        (-1e-17, 0.0),
        (-1e-15, 0.0),
        # Small angles are otherwise kept.
        (1e-15, 1e-15),
        (-1e-9, pytest.approx(tau - 1e-9, abs=5e-15)),
    ],
)
def test_positive_angle(angle, expected):
    assert positive_angle(angle) == expected


@pytest.mark.parametrize(
    ("e", "E"),
    [
        (0.0, 0.0),
        (0.0, radians(90)),
        (0.0, radians(270)),
        (0.75, 0.0),
        (0.75, radians(90)),
        (0.75, radians(270)),
        (0.75, radians(450)),
        (0.75, radians(-90)),
        (0.75, 0.000001),
        (0.99, radians(540)),
        (0.99999, radians(360)),
        (1.0, radians(90)),
        (1.0, radians(270)),
    ],
)
def test_eccentric_anomaly_from_mean(e, E):
    # These functions should round-trip, no matter what value is given (as
    # long as e <= 1.0).
    M = utilities.mean_anomaly_from_eccentric(e, E)
    assert utilities.eccentric_anomaly_from_mean(e, M) == pytest.approx(
        fmod(E, tau), abs=5e-8
    )


@pytest.mark.parametrize(
    ("M", "E", "f"),
    [
        pytest.param(0.0, 0.0, 0.0, id="periapsis"),
        # Near periapsis, M ~= (1 - e) * E and f ~= sqrt((1 + e) / (1 - e)) * E.
        pytest.param(0.00025, 0.001, 0.001 * sqrt(7), id="after periapsis"),
        pytest.param(
            radians(90), radians(125.140095), radians(157.802569), id="before apoapsis"
        ),
        pytest.param(pi, pi, pi, id="apoapsis"),
        pytest.param(
            radians(270), radians(234.859905), radians(202.197431), id="after apoapsis"
        ),
        pytest.param(
            tau - 0.00025, tau - 0.001, tau - 0.001 * sqrt(7), id="before periapsis"
        ),
    ],
)
@pytest.mark.parametrize("given", ["M", "E", "f"])
def test_anomaly(given, M, E, f):
    values = {"M": M, "E": E, "f": f}
    anomaly = Anomaly(**{given: values[given]})
    assert anomaly.M(e=0.75) == pytest.approx(M, abs=5e-8)
    assert anomaly.E(e=0.75) == pytest.approx(E, abs=5e-8)
    assert anomaly.f(e=0.75) == pytest.approx(f, abs=5e-8)


def test_anomaly_ignores_none():
    assert Anomaly(M=None, E=1.0, f=None).E(e=0.75) == 1.0


@pytest.mark.parametrize(
    ("arguments", "exception", "message"),
    [
        pytest.param({}, TypeError, "Required argument missing", id="missing"),
        pytest.param({"v": 1.0}, TypeError, "Invalid kwargs: v", id="unknown"),
        pytest.param(
            {"M": 1.0, "f": 1.0}, ValueError, "Only one anomaly", id="more than one"
        ),
    ],
)
def test_anomaly_invalid(arguments, exception, message):
    with pytest.raises(exception, match=message):
        Anomaly(**arguments)


@pytest.mark.parametrize(
    ("r", "v", "f"),
    [
        pytest.param(
            Position(0, 25000000, 0),
            Velocity(0, -1.5 * sqrt(earth.mu / 25000000), sqrt(earth.mu / 25000000)),
            radians(270),
            id="approaching",
        ),
        pytest.param(
            Position(0, -25000000, 0),
            Velocity(0, -1.5 * sqrt(earth.mu / 25000000), -sqrt(earth.mu / 25000000)),
            radians(90),
            id="departing",
        ),
    ],
)
def test_elements_from_state_vector_hyperbolic(r, v, f):
    # Polar trajectory, with periapsis above the north pole.
    elements = utilities.elements_from_state_vector(r, v, earth.mu)
    assert elements.a == pytest.approx(-20000000)
    assert elements.e == pytest.approx(1.5)
    assert elements.i == pytest.approx(radians(90))
    assert elements.raan == pytest.approx(radians(90))
    assert elements.arg_pe == pytest.approx(radians(90))
    assert elements.f == pytest.approx(f)


def test_elements_from_state_vector_parallel():
    # Moving straight up, where a rounding error makes the angular momentum
    # slightly more than zero.
    R = utilities.Position(3000000, 5000000, 7000000)
    V = utilities.Velocity(300.3, 500.5, 700.7)

    with pytest.raises(ValueError, match="zero or parallel"):
        utilities.elements_from_state_vector(R, V, mu=3.986004418e14)


def test_saved_state():
    orbit = KeplerianElements(a=10000000.0, body=earth)
    with pytest.raises(RuntimeError), utilities.saved_state(orbit):
        orbit.t = 1000
        raise RuntimeError
    assert orbit.t == 0
    assert orbit.body is earth


def test_impulse_from_finite():
    assert utilities.impulse_from_finite(acceleration=0.5, duration=60) == 30


@pytest.mark.parametrize(
    ("items", "expected"),
    [
        ([], []),
        ([1], [(1, None)]),
        ([1, 2, 3], [(1, 2), (2, 3), (3, None)]),
    ],
)
def test_lookahead(items, expected):
    assert list(utilities.lookahead(items)) == expected


def test_vector_components():
    position = Position.from_array([1.0, 2.0, 3.0])
    position.x += 10
    position.y += 20
    position.z += 30
    assert position.tolist() == [11.0, 22.0, 33.0]

    change = 2 * position - Position(1.0, 2.0, 3.0)
    assert isinstance(change, Position)
    assert (change.x, change.y, change.z) == (21.0, 42.0, 63.0)


@pytest.mark.parametrize("vector_type", [Position, Velocity])
def test_vector_repr(vector_type):
    vector = vector_type(1.5, -2.5, 3.5)
    # The numbers are shown as np.float64(...) by NumPy 2.
    recreated = eval(repr(vector), {"np": np, vector_type.__name__: vector_type})
    assert isinstance(recreated, vector_type)
    assert recreated.tolist() == [1.5, -2.5, 3.5]
    assert str(vector) == repr(vector)
