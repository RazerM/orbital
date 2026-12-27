import gc
import weakref

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.animation import AbstractMovieWriter
from numpy import cos, sin
from numpy.linalg import norm
from scipy.constants import kilo, mega, pi

from orbital import KeplerianElements, Maneuver, earth, plot2d, plot3d
from orbital.maneuver import (
    ChangePericenterBy,
    PropagateAnomalyBy,
    PropagateAnomalyTo,
    SetApocenterRadiusTo,
    SetPericenterAltitudeTo,
    SetPericenterRadiusTo,
)
from orbital.plotting import Plotter2D, Plotter3D


class PositionWriter(AbstractMovieWriter):
    """Movie writer that records the marker position per frame instead of saving."""

    def __init__(self, plotter):
        super().__init__()
        self.plotter = plotter
        self.positions = []

    def setup(self, fig, outfile, dpi=None):
        super().setup(fig, outfile, dpi)

    def grab_frame(self, **savefig_kwargs):
        position = self.plotter.pos_dot
        if isinstance(self.plotter, Plotter3D):
            self.positions.append(np.ravel(position.get_data_3d()))
        else:
            self.positions.append(np.ravel(position.get_data()))

    def finish(self):
        pass


@pytest.fixture(autouse=True)
def pyplot():
    # Use a non-interactive backend so the test suite opens no windows.
    plt.switch_backend("Agg")
    yield
    plt.close("all")


@pytest.mark.parametrize("plot", [plot2d, plot3d])
def test_animation_is_kept(plot):
    # Regression test for https://github.com/RazerM/orbital/issues/2.
    # Matplotlib halts animations once no references to them remain.
    orbit = KeplerianElements.with_period(90 * 60, body=earth)

    animation = weakref.ref(plot(orbit, animate=True))
    gc.collect()
    assert animation() is not None

    # Render once before closing to avoid Matplotlib's warning on undrawn
    # animations.
    plt.gcf().canvas.draw()

    plt.close()
    gc.collect()
    assert animation() is None


@pytest.mark.parametrize("projection", ["persp", "ortho"])
@pytest.mark.parametrize(("f", "hidden"), [(0, False), (pi / 2, False), (pi, True)])
def test_body_hides_far_side_of_orbit(projection, f, hidden):
    # Regression test for https://github.com/RazerM/orbital/issues/27.
    orbit = KeplerianElements.with_altitude(1500 * kilo, body=earth)
    orbit.propagate_anomaly_to(f=f)
    figure = plt.figure()
    axes = figure.add_subplot(projection="3d", proj_type=projection)
    plotter = Plotter3D(axes=axes)
    plotter.plot(orbit)

    # View from +x toward the origin: f=0 is in front of the body, f=pi/2 is
    # beside it, and f=pi is behind it.
    axes.view_init(elev=0, azim=0)
    figure.canvas.draw()

    assert np.isnan(plotter.pos_dot.get_xdata()).all() == hidden
    assert plotter.pos_dot.zorder > axes.collections[0].zorder

    orbit_hidden = np.isnan(axes.lines[0].get_xdata())
    assert orbit_hidden.any()
    assert not orbit_hidden.all()


@pytest.mark.parametrize(
    "operation",
    [
        SetPericenterRadiusTo(8 * mega),
        SetPericenterAltitudeTo(8 * mega - earth.mean_radius),
        ChangePericenterBy(-2 * mega),
    ],
    ids=lambda operation: type(operation).__name__,
)
def test_transfer_from_apocenter_to_pericenter(operation):
    orbit = KeplerianElements(a=15 * mega, e=1 / 3, body=earth)
    maneuver = Maneuver([PropagateAnomalyTo(M=pi), operation, PropagateAnomalyTo(M=0)])
    plot2d(orbit, maneuver=maneuver)

    (transfer,) = (
        line for line in plt.gca().lines if line.get_label() == "Lowered pericenter"
    )
    x = transfer.get_xdata()
    assert x[0] == pytest.approx(-20 * mega / kilo, abs=5e-8)
    assert x[-1] == pytest.approx(8 * mega / kilo, abs=5e-8)
    assert (transfer.get_ydata()[1:-1] < 0).all()


def test_2d_maneuver_positions():
    # All maneuver orbits are drawn in the initial orbit's perifocal axes,
    # so positions keep their angles relative to the initial periapsis.
    orbit = KeplerianElements(a=7 * mega, i=1, raan=1, arg_pe=1, M0=1, body=earth)
    maneuver = Maneuver.hohmann_transfer_to_radius(14 * mega) + Maneuver(
        PropagateAnomalyBy(M=pi / 2)
    )
    plot2d(orbit, maneuver=maneuver)

    for label, radius, angle in (
        ("Pericenter set here", 7 * mega, 1),
        ("Propagated position 1", 14 * mega, 1 + pi),
        ("Propagated position 2", 14 * mega, 1 + 3 * pi / 2),
    ):
        (position,) = (line for line in plt.gca().lines if line.get_label() == label)
        assert position.get_xydata()[0] == pytest.approx(
            [radius * cos(angle) / kilo, radius * sin(angle) / kilo], abs=5e-8
        )


@pytest.mark.parametrize("plotter_class", [Plotter2D, Plotter3D])
def test_animate_maneuver(plotter_class):
    # Regression test for https://github.com/RazerM/orbital/issues/9.
    orbit = KeplerianElements(a=7 * mega, i=1, raan=1, arg_pe=2, M0=2, body=earth)
    maneuver = Maneuver.hohmann_transfer_to_radius(14 * mega)
    burn = SetApocenterRadiusTo(14 * mega).velocity_delta(orbit)
    fastest = norm(orbit.v) + norm(burn)
    seconds_per_frame = 600

    plotter = plotter_class()
    animation = plotter.animate(
        orbit, maneuver=maneuver, speedup=30 * seconds_per_frame
    )
    writer = PositionWriter(plotter)
    animation.save("unused", writer=writer)
    positions = np.array(writer.positions) * kilo

    radii = norm(positions, axis=1)
    assert radii.min() == pytest.approx(7 * mega, abs=1)
    assert radii.max() == pytest.approx(14 * mega, abs=1)

    # Step size between frames never exceeds what the peak speed allows,
    # confirming the marker moves smoothly without jumping.
    distances = norm(np.diff(positions, axis=0), axis=1)
    assert distances.max() < fastest * seconds_per_frame
