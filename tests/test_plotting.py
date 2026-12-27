import gc
import weakref

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.animation import AbstractMovieWriter
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Line3D
from numpy import cos, hypot, sin
from numpy.linalg import norm
from scipy.constants import hour, kilo, mega, pi

from orbital import KeplerianElements, Maneuver, earth, plot2d, plot3d
from orbital.bodies import Body
from orbital.maneuver import (
    ChangeApocenterBy,
    ChangePericenterBy,
    Circularise,
    PropagateAnomalyBy,
    PropagateAnomalyTo,
    SetApocenterAltitudeTo,
    SetApocenterRadiusTo,
    SetPericenterAltitudeTo,
    SetPericenterHere,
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


@pytest.mark.parametrize(
    ("plot", "get_data", "p", "q"),
    [
        pytest.param(plot2d, Line2D.get_data, [1, 0], [0, 1], id="2d"),
        pytest.param(
            plot3d, Line3D.get_data_3d, [-cos(1), 0, sin(1)], [0, -1, 0], id="3d"
        ),
    ],
)
def test_orbit(plot, get_data, p, q):
    # The ascending node is on the y axis and periapsis is the highest point.
    orbit = KeplerianElements(
        a=20 * mega, e=0.5, i=1, raan=pi / 2, arg_pe=pi / 2, body=earth
    )
    orbit.propagate_anomaly_to(f=pi / 2)
    plot(orbit, title="Example orbit")
    assert plt.gca().get_title() == "Example orbit"

    line, position = plt.gca().lines[:2]
    semi_latus_rectum = 15 * mega / kilo
    assert np.ravel(get_data(position)) == pytest.approx(
        semi_latus_rectum * np.array(q), abs=5e-8
    )

    points = np.transpose(get_data(line))
    periapsis = 10 * mega / kilo * np.array(p)
    assert points[0] == pytest.approx(periapsis, abs=5e-8)
    assert points[-1] == pytest.approx(periapsis, abs=5e-8)

    radii = norm(points, axis=1)
    assert radii.max() == pytest.approx(30 * mega / kilo, rel=1e-3)
    # Every point is in the orbital plane, on an ellipse with the body at a focus.
    assert hypot(points @ p, points @ q) == pytest.approx(radii)
    assert radii + 0.5 * (points @ p) == pytest.approx(
        np.full(len(points), semi_latus_rectum)
    )


@pytest.mark.parametrize(
    ("plotter_class", "axes_options"),
    [
        pytest.param(Plotter2D, {}, id="2d"),
        pytest.param(
            Plotter3D,
            {"projection": "3d", "proj_type": "ortho", "elev": 90, "azim": -90},
            id="3d from above",
        ),
        pytest.param(
            Plotter3D,
            {"projection": "3d", "proj_type": "ortho", "elev": 0, "azim": -90},
            id="3d from the side",
        ),
    ],
)
def test_body_is_round_and_to_scale(plotter_class, axes_options):
    body = Body(
        mass=5e24,
        mu=4e14,
        mean_radius=5 * mega,
        equatorial_radius=5 * mega,
        polar_radius=5 * mega,
        plot_color="red",
    )
    orbit = KeplerianElements(a=15 * mega, e=0.6, body=body)
    figure, axes = plt.subplots(subplot_kw=axes_options)
    plotter_class(axes=axes).plot(orbit)
    figure.canvas.draw()

    # buffer_rgba() rows count downward, unlike window coordinates.
    pixels = np.flipud(figure.canvas.buffer_rgba())
    rows, columns = (pixels == [255, 0, 0, 255]).all(axis=2).nonzero()
    width = np.ptp(columns)
    height = np.ptp(rows)
    assert width == pytest.approx(height, abs=2)

    # The 3D body's mesh lines cover its rim, so its red pixel width is approximate.
    orbit_extent = axes.lines[0].get_window_extent()
    assert width == pytest.approx(orbit_extent.width * 10 / 30, rel=0.15)

    # Apoapsis is 24 Mm to the left of the body and periapsis 6 Mm to the right.
    assert [columns.mean(), rows.mean()] == pytest.approx(
        [
            orbit_extent.x0 + orbit_extent.width * 24 / 30,
            orbit_extent.y0 + orbit_extent.height / 2,
        ],
        abs=2,
    )


@pytest.mark.parametrize(
    ("plotter_class", "projection"), [(Plotter2D, None), (Plotter3D, "3d")]
)
def test_plot_on_existing_axes(plotter_class, projection):
    orbit = KeplerianElements(a=7 * mega, body=earth)
    figure, (axes, other_axes) = plt.subplots(
        ncols=2, subplot_kw={"projection": projection}
    )
    plotter = plotter_class(axes=axes, num_points=50)
    plotter.plot(orbit)

    assert len(axes.lines[0].get_xdata()) == 50
    assert not other_axes.lines
    assert plotter.fig is figure
    assert plt.get_fignums() == [figure.number]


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
    plotter.pos_dot.set_color("magenta")

    # View from +x toward the origin: f=0 is in front of the body, f=pi/2 is
    # beside it, and f=pi is behind it.
    axes.view_init(elev=0, azim=0)
    figure.canvas.draw()

    pixels = np.asarray(figure.canvas.buffer_rgba())
    assert (pixels == [255, 0, 255, 255]).all(axis=2).any() != hidden

    assert np.isnan(plotter.pos_dot.get_xdata()).all() == hidden
    assert plotter.pos_dot.zorder > axes.collections[0].zorder

    orbit_hidden = np.isnan(axes.lines[0].get_xdata())
    assert orbit_hidden.any()
    assert not orbit_hidden.all()


@pytest.mark.parametrize(
    ("operation", "label", "apocenter_radius"),
    [
        pytest.param(
            SetApocenterRadiusTo(30 * mega),
            "Raised apocenter",
            30 * mega,
            id="raise to radius",
        ),
        pytest.param(
            SetApocenterRadiusTo(15 * mega),
            "Lowered apocenter",
            15 * mega,
            id="lower to radius",
        ),
        pytest.param(
            SetApocenterAltitudeTo(30 * mega - earth.mean_radius),
            "Raised apocenter",
            30 * mega,
            id="raise to altitude",
        ),
        pytest.param(
            SetApocenterAltitudeTo(15 * mega - earth.mean_radius),
            "Lowered apocenter",
            15 * mega,
            id="lower to altitude",
        ),
        pytest.param(
            ChangeApocenterBy(10 * mega), "Raised apocenter", 30 * mega, id="raise by"
        ),
        pytest.param(
            ChangeApocenterBy(-5 * mega), "Lowered apocenter", 15 * mega, id="lower by"
        ),
    ],
)
def test_transfer_from_pericenter_to_apocenter(operation, label, apocenter_radius):
    orbit = KeplerianElements(a=15 * mega, e=1 / 3, body=earth)
    maneuver = Maneuver([PropagateAnomalyTo(M=0), operation, PropagateAnomalyTo(M=pi)])
    plot2d(orbit, maneuver=maneuver)

    (transfer,) = (line for line in plt.gca().lines if line.get_label() == label)
    x = transfer.get_xdata()
    assert x[0] == pytest.approx(10 * mega / kilo, abs=5e-8)
    assert x[-1] == pytest.approx(-apocenter_radius / kilo, abs=5e-8)
    assert (transfer.get_ydata()[1:-1] > 0).all()


@pytest.mark.parametrize(
    ("operation", "label", "pericenter_radius"),
    [
        pytest.param(
            SetPericenterRadiusTo(12 * mega),
            "Raised pericenter",
            12 * mega,
            id="raise to radius",
        ),
        pytest.param(
            SetPericenterRadiusTo(8 * mega),
            "Lowered pericenter",
            8 * mega,
            id="lower to radius",
        ),
        pytest.param(
            SetPericenterAltitudeTo(12 * mega - earth.mean_radius),
            "Raised pericenter",
            12 * mega,
            id="raise to altitude",
        ),
        pytest.param(
            SetPericenterAltitudeTo(8 * mega - earth.mean_radius),
            "Lowered pericenter",
            8 * mega,
            id="lower to altitude",
        ),
        pytest.param(
            ChangePericenterBy(2 * mega), "Raised pericenter", 12 * mega, id="raise by"
        ),
        pytest.param(
            ChangePericenterBy(-2 * mega), "Lowered pericenter", 8 * mega, id="lower by"
        ),
    ],
)
def test_transfer_from_apocenter_to_pericenter(operation, label, pericenter_radius):
    orbit = KeplerianElements(a=15 * mega, e=1 / 3, body=earth)
    maneuver = Maneuver([PropagateAnomalyTo(M=pi), operation, PropagateAnomalyTo(M=0)])
    plot2d(orbit, maneuver=maneuver)

    (transfer,) = (line for line in plt.gca().lines if line.get_label() == label)
    x = transfer.get_xdata()
    assert x[0] == pytest.approx(-20 * mega / kilo, abs=5e-8)
    assert x[-1] == pytest.approx(pericenter_radius / kilo, abs=5e-8)
    assert (transfer.get_ydata()[1:-1] < 0).all()


@pytest.mark.parametrize(
    ("start", "operation", "label", "radius", "opposite_radius"),
    [
        pytest.param(
            0,
            SetApocenterRadiusTo(8 * mega),
            "Lowered apocenter",
            10 * mega,
            8 * mega,
            id="apocenter below pericenter",
        ),
        pytest.param(
            pi,
            SetPericenterRadiusTo(24 * mega),
            "Raised pericenter",
            -20 * mega,
            -24 * mega,
            id="pericenter above apocenter",
        ),
    ],
)
def test_transfer_after_swapping_apsides(
    start, operation, label, radius, opposite_radius
):
    orbit = KeplerianElements(a=15 * mega, e=1 / 3, body=earth)
    maneuver = Maneuver(
        [PropagateAnomalyTo(M=start), operation, PropagateAnomalyBy(M=pi)]
    )
    plot2d(orbit, maneuver=maneuver)

    (transfer,) = (line for line in plt.gca().lines if line.get_label() == label)
    x = transfer.get_xdata()
    assert x[0] == pytest.approx(radius / kilo, abs=5e-8)
    assert x[-1] == pytest.approx(-opposite_radius / kilo, abs=5e-8)
    y = transfer.get_ydata()
    # Counterclockwise from +x goes through y > 0; from -x goes through y < 0.
    assert (y[1:-1] * radius > 0).all()


@pytest.mark.parametrize(
    ("maneuver", "label", "apocenter_radius", "pericenter_radius"),
    [
        pytest.param(
            Maneuver.set_apocenter_radius_to(30 * mega),
            "Raised apocenter",
            30 * mega,
            10 * mega,
            id="apocenter radius",
        ),
        pytest.param(
            Maneuver.set_apocenter_altitude_to(30 * mega - earth.mean_radius),
            "Raised apocenter",
            30 * mega,
            10 * mega,
            id="apocenter altitude",
        ),
        pytest.param(
            Maneuver.change_apocenter_by(10 * mega),
            "Raised apocenter",
            30 * mega,
            10 * mega,
            id="apocenter change",
        ),
        pytest.param(
            Maneuver.set_pericenter_radius_to(8 * mega),
            "Lowered pericenter",
            20 * mega,
            8 * mega,
            id="pericenter radius",
        ),
        pytest.param(
            Maneuver.set_pericenter_altitude_to(8 * mega - earth.mean_radius),
            "Lowered pericenter",
            20 * mega,
            8 * mega,
            id="pericenter altitude",
        ),
        pytest.param(
            Maneuver.change_pericenter_by(-2 * mega),
            "Lowered pericenter",
            20 * mega,
            8 * mega,
            id="pericenter change",
        ),
        pytest.param(
            Maneuver.set_pericenter_radius_to(8 * mega) + PropagateAnomalyBy(M=2 * pi),
            "Lowered pericenter",
            20 * mega,
            8 * mega,
            id="pericenter radius and one orbit",
        ),
        pytest.param(
            Maneuver.set_pericenter_altitude_to(8 * mega - earth.mean_radius)
            + PropagateAnomalyBy(M=2 * pi),
            "Lowered pericenter",
            20 * mega,
            8 * mega,
            id="pericenter altitude and one orbit",
        ),
        pytest.param(
            Maneuver.change_pericenter_by(-2 * mega) + PropagateAnomalyBy(M=2 * pi),
            "Lowered pericenter",
            20 * mega,
            8 * mega,
            id="pericenter change and one orbit",
        ),
        pytest.param(
            Maneuver.set_apocenter_radius_to(30 * mega) + PropagateAnomalyBy(M=7),
            "Raised apocenter",
            30 * mega,
            10 * mega,
            id="more than one orbit",
        ),
        pytest.param(
            PropagateAnomalyTo(M=pi) + Circularise(),
            "Circularised",
            20 * mega,
            20 * mega,
            id="circularise at apocenter",
        ),
        pytest.param(
            PropagateAnomalyTo(M=0) + Circularise(raise_pericenter=False),
            "Circularised",
            10 * mega,
            10 * mega,
            id="circularise at pericenter",
        ),
    ],
)
def test_whole_orbit_after_burn(maneuver, label, apocenter_radius, pericenter_radius):
    orbit = KeplerianElements(a=15 * mega, e=1 / 3, body=earth)
    plot2d(orbit, maneuver=maneuver)

    (line,) = (line for line in plt.gca().lines if line.get_label() == label)
    points = line.get_xydata()
    assert points[0] == pytest.approx(points[-1], abs=5e-8)
    radii = norm(points, axis=1)
    assert radii.max() == pytest.approx(apocenter_radius / kilo, rel=1e-3)
    assert radii.min() == pytest.approx(pericenter_radius / kilo, rel=1e-3)


@pytest.mark.parametrize("M0", [1, 2, 3, 4, 5])
def test_whole_orbit_after_burn_with_rounding_error(M0):
    # Rounding errors put the true anomaly slightly after zero for some orbits.
    orbit = KeplerianElements(a=7 * mega, i=0.5, M0=M0, body=earth)
    maneuver = Maneuver(
        [
            SetPericenterHere(),
            SetApocenterRadiusTo(14 * mega),
            PropagateAnomalyBy(M=2 * pi),
        ]
    )
    plot2d(orbit, maneuver=maneuver)

    (line,) = (
        line for line in plt.gca().lines if line.get_label() == "Raised apocenter"
    )
    radii = norm(line.get_xydata(), axis=1)
    assert radii.max() == pytest.approx(14 * mega / kilo, rel=1e-3)


def test_2d_maneuver_positions():
    # All maneuver orbits are drawn in the initial orbit's perifocal axes,
    # so positions keep their angles relative to the initial periapsis.
    orbit = KeplerianElements(a=7 * mega, i=1, raan=1, arg_pe=1, M0=1, body=earth)
    maneuver = Maneuver.hohmann_transfer_to_radius(14 * mega) + Maneuver(
        PropagateAnomalyBy(M=pi / 2)
    )
    plot2d(orbit, maneuver=maneuver)

    assert [text.get_text() for text in plt.gca().get_legend().get_texts()] == [
        "Initial orbit",
        "Pericenter set here",
        "Raised apocenter",
        "Propagated position 1",
        "Circularised",
        "Propagated position 2",
    ]
    for label, radius, angle in (
        ("Pericenter set here", 7 * mega, 1),
        ("Propagated position 1", 14 * mega, 1 + pi),
        ("Propagated position 2", 14 * mega, 1 + 3 * pi / 2),
    ):
        (position,) = (line for line in plt.gca().lines if line.get_label() == label)
        assert position.get_xydata()[0] == pytest.approx(
            [radius * cos(angle) / kilo, radius * sin(angle) / kilo], abs=5e-8
        )


def test_3d_maneuver():
    # The ascending node is on the y axis and periapsis is the highest point.
    orbit = KeplerianElements(
        a=15 * mega, e=1 / 3, i=1, raan=pi / 2, arg_pe=pi / 2, body=earth
    )
    maneuver = Maneuver(
        [
            PropagateAnomalyTo(M=pi),
            ChangePericenterBy(-2 * mega),
            PropagateAnomalyTo(M=0),
        ]
    )
    plot3d(orbit, maneuver=maneuver)

    assert [text.get_text() for text in plt.gca().get_legend().get_texts()] == [
        "Initial orbit",
        "Propagated position 1",
        "Lowered pericenter",
        "Propagated position 2",
    ]
    _, burn, transfer, end = (
        np.transpose(line.get_data_3d()) for line in plt.gca().lines[:4]
    )
    toward_periapsis = np.array([-cos(1), 0, sin(1)])
    apoapsis = -20 * mega / kilo * toward_periapsis
    periapsis = 8 * mega / kilo * toward_periapsis
    assert burn[0] == pytest.approx(apoapsis, abs=5e-8)
    assert transfer[0] == pytest.approx(apoapsis, abs=5e-8)
    assert transfer[-1] == pytest.approx(periapsis, abs=5e-8)
    assert end[0] == pytest.approx(periapsis, abs=5e-8)

    # The transfer climbs through the ascending node.
    assert (transfer[1:-1, 1] > 0).all()


@pytest.mark.parametrize(
    "maneuver",
    [Maneuver.set_inclination_to(1.5), Maneuver.change_inclination_by(0.5)],
    ids=["set", "change"],
)
def test_inclination_change(maneuver):
    # The ascending node is on the y axis, so the burn turns the orbit about it.
    orbit = KeplerianElements(
        a=20 * mega, e=0.5, i=1, raan=pi / 2, arg_pe=1, body=earth
    )
    plot3d(orbit, maneuver=maneuver)
    initial, burn, changed = (
        np.transpose(line.get_data_3d()) for line in plt.gca().lines[:3]
    )
    assert plt.gca().lines[2].get_label() == "Changed inclination"
    node_radius = 15 * mega / (1 + 0.5 * cos(1)) / kilo
    assert burn[0] == pytest.approx([0, node_radius, 0], abs=5e-8)
    distance = initial[:, 2] / sin(1)
    assert changed == pytest.approx(
        np.column_stack([-cos(1.5) * distance, initial[:, 1], sin(1.5) * distance]),
        abs=5e-8,
    )

    # 2D plots show the plane of the orbit, where the burn changes nothing.
    plot2d(orbit, maneuver=maneuver)
    initial, _, changed = (line.get_xydata() for line in plt.gca().lines)
    assert changed == pytest.approx(initial, abs=5e-8)


@pytest.mark.parametrize("plot", [plot2d, plot3d])
def test_plotting_maneuver_keeps_orbit(plot):
    orbit = KeplerianElements(a=7 * mega, i=1, raan=1, arg_pe=1, M0=1, body=earth)
    old_position = orbit.r
    old_velocity = orbit.v
    plot(orbit, maneuver=Maneuver.hohmann_transfer_to_radius(14 * mega))
    assert orbit.t == 0
    assert orbit.r == pytest.approx(old_position)
    assert orbit.v == pytest.approx(old_velocity)
    assert orbit.body is earth


@pytest.mark.parametrize("plot", [plot2d, plot3d])
def test_animation_speedup(plot):
    orbit = KeplerianElements.with_period(90 * 60, body=earth)
    animation = plot(orbit, title="Example orbit", animate=True, speedup=90 * 60)
    plt.gcf().canvas.draw()
    assert plt.gca().get_title() == "Example orbit"

    # At this speed, one orbit takes one second.
    frames = list(animation.new_frame_seq())
    milliseconds = len(frames) * animation.event_source.interval
    assert milliseconds == pytest.approx(1000, rel=0.05)


@pytest.mark.parametrize("plotter_class", [Plotter2D, Plotter3D])
def test_animate_orbit(plotter_class):
    orbit = KeplerianElements.with_period(12 * hour, e=0.5, body=earth)
    orbit.t = 5000
    seconds_per_frame = 2000

    # Animations run at 30 frames per second.
    plotter = plotter_class()
    animation = plotter.animate(orbit, speedup=30 * seconds_per_frame)
    writer = PositionWriter(plotter)
    animation.save("unused", writer=writer)
    positions = np.array(writer.positions) * kilo

    assert orbit.t == 5000
    assert len(positions) * seconds_per_frame == pytest.approx(
        orbit.T, abs=seconds_per_frame
    )
    for position in positions:
        assert position[:2] == pytest.approx(orbit.r[:2], abs=5e-5)
        orbit.t += seconds_per_frame


@pytest.mark.parametrize("plotter_class", [Plotter2D, Plotter3D])
def test_animate_maneuver(plotter_class):
    # Regression test for https://github.com/RazerM/orbital/issues/9.
    orbit = KeplerianElements(a=7 * mega, i=1, raan=1, arg_pe=2, M0=2, body=earth)
    orbit.t = 5000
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

    # One initial orbit, half a transfer orbit, and one final orbit.
    duration = orbit.T * (1 + 1.5**1.5 / 2 + 2**1.5)
    assert len(positions) * seconds_per_frame == pytest.approx(
        duration, abs=3 * seconds_per_frame
    )

    radii = norm(positions, axis=1)
    assert radii.min() == pytest.approx(7 * mega, abs=1)
    assert radii.max() == pytest.approx(14 * mega, abs=1)

    # Step size between frames never exceeds what the peak speed allows,
    # confirming the marker moves smoothly without jumping.
    distances = norm(np.diff(positions, axis=0), axis=1)
    assert distances.max() < fastest * seconds_per_frame

    assert orbit.t == 5000
    assert orbit.a == pytest.approx(7 * mega)
    legend = plotter.axes.get_legend()
    assert legend.get_texts()[-1].get_text() == "Current position"
