import gc
import unittest
import weakref

import matplotlib.pyplot as plt
import numpy as np
import numpy.testing
from numpy import cos, sin
from scipy.constants import kilo, mega, pi

from orbital import KeplerianElements, Maneuver, earth, plot2d, plot3d
from orbital.maneuver import (
    ChangePericenterBy,
    PropagateAnomalyBy,
    PropagateAnomalyTo,
    SetPericenterAltitudeTo,
    SetPericenterRadiusTo,
)
from orbital.plotting import Plotter3D


class TestPlotting(unittest.TestCase):
    def setUp(self):
        # Use a non-interactive backend so the test suite opens no windows.
        plt.switch_backend("Agg")

    def test_animation_is_kept(self):
        # Regression test for https://github.com/RazerM/orbital/issues/2.
        # Matplotlib halts animations once no references to them remain.
        orbit = KeplerianElements.with_period(90 * 60, body=earth)

        for plot in (plot2d, plot3d):
            animation = weakref.ref(plot(orbit, animate=True))
            gc.collect()
            self.assertIsNotNone(animation())

            # Render once before closing to avoid Matplotlib's warning on undrawn
            # animations.
            plt.gcf().canvas.draw()

            plt.close()
            gc.collect()
            self.assertIsNone(animation())

    def test_body_hides_far_side_of_orbit(self):
        # Regression test for https://github.com/RazerM/orbital/issues/27.
        orbit = KeplerianElements.with_altitude(1500 * kilo, body=earth)

        for projection in ("persp", "ortho"):
            for f, hidden in ((0, False), (pi / 2, False), (pi, True)):
                orbit.propagate_anomaly_to(f=f)
                figure = plt.figure()
                axes = figure.add_subplot(projection="3d", proj_type=projection)
                plotter = Plotter3D(axes=axes)
                plotter.plot(orbit)

                # View from +x toward the origin: f=0 is in front of the body,
                # f=pi/2 is beside it, and f=pi is behind it.
                axes.view_init(elev=0, azim=0)
                figure.canvas.draw()

                self.assertEqual(np.isnan(plotter.pos_dot.get_xdata()).all(), hidden)
                self.assertGreater(plotter.pos_dot.zorder, axes.collections[0].zorder)

                orbit_hidden = np.isnan(axes.lines[0].get_xdata())
                self.assertTrue(orbit_hidden.any())
                self.assertFalse(orbit_hidden.all())

                plt.close(figure)

    def test_transfer_from_apocenter_to_pericenter(self):
        orbit = KeplerianElements(a=15 * mega, e=1 / 3, body=earth)

        for operation in (
            SetPericenterRadiusTo(8 * mega),
            SetPericenterAltitudeTo(8 * mega - earth.mean_radius),
            ChangePericenterBy(-2 * mega),
        ):
            maneuver = Maneuver(
                [PropagateAnomalyTo(M=pi), operation, PropagateAnomalyTo(M=0)]
            )
            plot2d(orbit, maneuver=maneuver)

            (transfer,) = (
                line
                for line in plt.gca().lines
                if line.get_label() == "Lowered pericenter"
            )
            x = transfer.get_xdata()
            self.assertAlmostEqual(x[0], -20 * mega / kilo)
            self.assertAlmostEqual(x[-1], 8 * mega / kilo)
            self.assertTrue((transfer.get_ydata()[1:-1] < 0).all())

            plt.close()

    def test_2d_maneuver_positions(self):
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
            (position,) = (
                line for line in plt.gca().lines if line.get_label() == label
            )
            numpy.testing.assert_almost_equal(
                position.get_xydata()[0],
                [radius * cos(angle) / kilo, radius * sin(angle) / kilo],
            )

        plt.close()
