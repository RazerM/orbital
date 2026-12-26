import gc
import unittest
import weakref

import matplotlib.pyplot as plt

from orbital import KeplerianElements, earth, plot2d, plot3d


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
