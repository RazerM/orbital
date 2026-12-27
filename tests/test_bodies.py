from unittest.mock import Mock

import pytest

from orbital import KeplerianElements, bodies, earth
from orbital.bodies import Body


@pytest.mark.parametrize(
    "name",
    ["mercury", "venus", "earth", "mars", "jupiter", "saturn", "uranus", "neptune"],
)
def test_repr_of_built_in_body(name):
    body = getattr(bodies, name)
    assert repr(body) == f"orbital.bodies.{name}"

    printer = Mock()
    body._repr_pretty_(printer, cycle=False)
    printer.text.assert_called_once_with(f"orbital.bodies.{name}")


def test_repr_of_orbit_around_built_in_body():
    orbit = KeplerianElements(a=10000000.0, body=earth)
    assert "body=orbital.bodies.earth" in repr(orbit)


def test_repr_of_custom_body():
    body = Body(
        mass=1, mu=2, mean_radius=3, equatorial_radius=4, polar_radius=5, plot_color="r"
    )
    assert repr(body) == (
        "Body(mass=1, mu=2, mean_radius=3, equatorial_radius=4, polar_radius=5,"
        " apoapsis_names=[], periapsis_names=[], plot_color='r')"
    )
