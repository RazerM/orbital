from math import fmod, inf, isnan, nan, radians, tau

import pytest

from orbital import utilities
from orbital.utilities import mod, positive_angle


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


def test_elements_from_state_vector_parallel():
    # Moving straight up, where a rounding error makes the angular momentum
    # slightly more than zero.
    R = utilities.Position(3000000, 5000000, 7000000)
    V = utilities.Velocity(300.3, 500.5, 700.7)

    with pytest.raises(ValueError, match="zero or parallel"):
        utilities.elements_from_state_vector(R, V, mu=3.986004418e14)
