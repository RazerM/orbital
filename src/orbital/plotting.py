"""plotting module for orbital

This implementation was inspired by poliastro (c) 2012 Juan Luis Cano (BSD License)
"""

# encoding: utf-8
from copy import copy
from itertools import pairwise

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Line3D
from numpy import arctan2, cos, dot, sin
from numpy.linalg import norm
from scipy.constants import kilo, pi

from .utilities import (
    SMALL_NUMBER,
    lookahead,
    orbit_radius,
    saved_state,
    uvw_from_elements,
)

__all__ = [
    "Plotter2D",
    "Plotter3D",
    "plot",
    "plot2d",
    "plot3d",
]


def plot2d(orbit, title="", maneuver=None, animate=False, speedup=5000):
    """Convenience function to 2D plot orbit in a new figure."""
    plotter = Plotter2D()
    if animate:
        return plotter.animate(orbit, title=title, maneuver=maneuver, speedup=speedup)
    else:
        plotter.plot(orbit, title=title, maneuver=maneuver)


def plot3d(orbit, title="", maneuver=None, animate=False, speedup=5000):
    """Convenience function to 3D plot orbit in a new figure."""
    plotter = Plotter3D()
    if animate:
        return plotter.animate(orbit, title=title, maneuver=maneuver, speedup=speedup)
    else:
        plotter.plot(orbit, title=title, maneuver=maneuver)


plot = plot2d


def _keep_animation(fig, ani):
    """Tie an animation's lifetime to its figure.

    Matplotlib stops an animation as soon as no references to it remain.
    Registering a close-event callback that captures ``ani`` keeps it alive
    with the figure until the figure is closed.
    """
    fig.canvas.mpl_connect("close_event", lambda event: ani)


def _animate(fig, move_position, orbit, maneuver, speedup):
    """Build and attach a Matplotlib animation of an orbit or maneuver.

    Without a maneuver, animates one period of the orbit. With a maneuver,
    animates one period of the initial orbit, each timed leg of the maneuver,
    and one period of the final orbit before repeating.
    """
    laps = [(copy(orbit), orbit.T)]
    if maneuver is not None:
        final_orbit = copy(orbit)
        states = final_orbit.apply_maneuver(maneuver, iter=True, copy=True)
        orbits = [*(current_orbit for current_orbit, _ in states), final_orbit]
        for current_orbit, next_orbit in pairwise(orbits):
            # Skip instantaneous operations, which have no duration to animate.
            if next_orbit.t > current_orbit.t:
                laps.append((current_orbit, next_orbit.t - current_orbit.t))
        laps.append((final_orbit, final_orbit.T))

    frames_per_second = 30
    frames = [
        (current_orbit, t)
        for current_orbit, duration in laps
        for t in current_orbit.t + np.arange(0, duration, speedup / frames_per_second)
    ]

    def animate(frame):
        current_orbit, t = frame
        current_orbit.t = t
        move_position(current_orbit)

    # blit=True causes an error on OS X, disable for now.
    ani = animation.FuncAnimation(
        fig, animate, frames, interval=1000 / frames_per_second, blit=False
    )
    _keep_animation(fig, ani)

    return ani


class _OrbitLine3D(Line3D):
    """3D line that hides segments behind the central body.

    Matplotlib's 3D axes draw surfaces over lines regardless of depth. This
    subclass draws above the body surface and masks out points occluded by the
    body for the current view (perspective or orthographic) at draw time.
    """

    # 3D surfaces start at zorder 2.5 and legends sit at 5, so 4.5 places lines
    # above the body and below the legend.
    zorder = 4.5

    @classmethod
    def from_line(cls, line, body_radius):
        # Axes.plot always constructs a Line3D; reassigning __class__ mirrors
        # how Matplotlib itself promotes Line2D to Line3D.
        line.__class__ = cls
        line.zorder = cls.zorder
        line.body_radius = body_radius
        return line

    def draw(self, renderer):
        projection = self.axes.M
        points = self._interpolated_points()
        x, y, depth = proj3d.proj_transform(*points, projection)

        # Shifting projected depth gives a closer point on the same line of
        # sight, which works for both perspective and orthographic views.
        nearer = proj3d.inv_transform(x, y, depth - 1, np.linalg.inv(projection))
        to_viewer = np.array(nearer[:3]) - points
        to_viewer /= norm(to_viewer, axis=0)

        # A point is occluded if the ray toward the viewer heads toward the
        # origin and passes closer to it than the body's radius.
        radius = norm(points, axis=0)
        along = np.sum(points * to_viewer, axis=0)
        behind = (along < 0) & (radius**2 - along**2 < self.body_radius**2)
        inside = radius < self.body_radius

        # Mask hidden points with NaN in the 2D projection, leaving the 3D data
        # intact for future redraws.
        self.set_data(np.where(behind | inside, np.nan, x), y)
        Line2D.draw(self, renderer)

    def _interpolated_points(self):
        """Subdivide each segment into ten parts so breaks land near the body edge."""
        points = np.array(self.get_data_3d(), dtype=float)
        indices = np.arange(points.shape[1])
        steps = np.linspace(0, indices[-1], 10 * indices[-1] + 1)
        return np.array([np.interp(steps, indices, row) for row in points])


class Plotter2D:
    """2D Plotter

    Handles still and animated plots of an orbit.
    """

    def __init__(self, axes=None, num_points=100):
        if axes:
            self.fig = axes.get_figure()
        else:
            self.fig = plt.figure()
            axes = self.fig.add_subplot(111)

        self.axes = axes
        self.axes.set_aspect(1)
        self.axes.set_xlabel("$p$ [km]")
        self.axes.set_ylabel("$q$ [km]")

        self.points_per_rad = num_points / (2 * pi)

    def plot(self, orbit, maneuver=None, title=""):
        # Perifocal unit vectors (p, q, w) defining the plot's reference axes.
        self._pqw = uvw_from_elements(orbit.i, orbit.raan, orbit.arg_pe, f=0)

        self._plot_body(orbit)

        if maneuver is None:
            self._plot_orbit(orbit)
            self.pos_dot = self._plot_position(orbit)
        else:
            self._plot_orbit(orbit, label="Initial orbit")
            self.propagate_counter = 1

            states = lookahead(
                orbit.apply_maneuver(maneuver, iter=True, copy=True),
                fillvalue=(None, None),
            )

            with saved_state(orbit):
                for (current_orbit, operation), (_, next_operation) in states:
                    with saved_state(current_orbit):
                        operation.plot(current_orbit, self, next_operation)
            self.axes.legend()
        self.axes.set_title(title)

    def animate(self, orbit, speedup=5000, title="", maneuver=None):
        self.plot(orbit, title=title, maneuver=maneuver)
        if maneuver is not None:
            self.pos_dot = self._plot_position(orbit, label="Current position")
            # Pin the legend so Matplotlib does not recompute "best" placement
            # on every frame, which is slow in 3D and can move the legend.
            self.axes.legend(loc="lower right")

        pqw = self._pqw

        def move_position(current_orbit):
            x, y, _ = self._perifocal_coords(current_orbit, current_orbit.f, pqw)
            self.pos_dot.set_data([x], [y])

        return _animate(self.fig, move_position, orbit, maneuver, speedup)

    @classmethod
    def _perifocal_coords(cls, orbit, f, pqw):
        angle = cls._periapsis_angle(orbit, pqw) + f
        pos = np.array([cos(angle), sin(angle), 0 * f])
        pos *= orbit_radius(orbit.a, orbit.e, f)
        pos /= kilo
        return pos

    @staticmethod
    def _periapsis_angle(orbit, pqw):
        """Return the angle in the plot from the p axis to the orbit's periapsis."""
        p, q, w = pqw
        periapsis, _, normal = uvw_from_elements(orbit.i, orbit.raan, orbit.arg_pe, f=0)

        # Rotate the orbit's plane into the plot's plane about their line of
        # intersection so points along the inclination-change node stay fixed.
        turn = dot(periapsis, w) / max(1 + dot(normal, w), SMALL_NUMBER)
        periapsis = periapsis - turn * (normal + w)

        return arctan2(dot(periapsis, q), dot(periapsis, p))

    def _plot_orbit(self, orbit, f1=0, f2=2 * pi, label=None):
        if f2 < f1:
            f2 += 2 * pi

        num_points = self.points_per_rad * (f2 - f1)
        f = np.linspace(f1, f2, int(num_points))

        pos = self._perifocal_coords(orbit, f, self._pqw)

        self.axes.plot(pos[0, :], pos[1, :], "--", linewidth=1, label=label)

    def _plot_position(self, orbit, f=None, propagated=False, label=None):
        if f is None:
            f = orbit.f

        pos = self._perifocal_coords(orbit, f, self._pqw)

        if propagated:
            if label is not None:
                raise TypeError("propagated flag sets label automatically")

            label = f"Propagated position {self.propagate_counter}"
            self.propagate_counter += 1

        (pos_dot,) = self.axes.plot(pos[0], pos[1], "o", label=label)

        return pos_dot

    def _plot_body(self, orbit):
        color = "#EBEBEB"
        if orbit.body.plot_color is not None:
            color = orbit.body.plot_color
        self.axes.add_patch(
            Circle((0, 0), orbit.body.mean_radius / kilo, linewidth=0, color=color)
        )


class Plotter3D:
    """3D Plotter

    Handles still and animated plots of an orbit.
    """

    def __init__(self, axes=None, num_points=100):
        if axes:
            self.fig = axes.get_figure()
        else:
            self.fig = plt.figure()
            axes = self.fig.add_subplot(111, projection="3d")
        self.axes = axes
        self.axes.set_xlabel("$x$ [km]")
        self.axes.set_ylabel("$y$ [km]")
        self.axes.set_zlabel("$z$ [km]")

        # These are used to fix aspect ratio of final plot.
        # See Plotter3D._force_aspect()
        self._coords_x = np.array(0)
        self._coords_y = np.array(0)
        self._coords_z = np.array(0)

        self.points_per_rad = num_points / (2 * pi)

    def plot(self, orbit, maneuver=None, title=""):
        self._plot_body(orbit)

        if maneuver is None:
            self._plot_orbit(orbit)
            self.pos_dot = self._plot_position(orbit)
        else:
            self._plot_orbit(orbit, label="Initial orbit")
            self.propagate_counter = 1

            states = lookahead(
                orbit.apply_maneuver(maneuver, iter=True, copy=True),
                fillvalue=(None, None),
            )

            with saved_state(orbit):
                for (current_orbit, operation), (_, next_operation) in states:
                    with saved_state(current_orbit):
                        operation.plot(current_orbit, self, next_operation)
            self.axes.legend()
        self.axes.set_title(title)

        self._force_aspect()

    def animate(self, orbit, speedup=5000, title="", maneuver=None):
        self.plot(orbit, title=title, maneuver=maneuver)
        if maneuver is not None:
            self.pos_dot = self._plot_position(orbit, label="Current position")
            # Pin the legend so Matplotlib does not recompute "best" placement
            # on every frame, which is slow in 3D and can move the legend.
            self.axes.legend(loc="upper right")

        def move_position(current_orbit):
            x, y, z = self._xyz_coords(current_orbit, current_orbit.f)
            self.pos_dot.set_data([x], [y])
            self.pos_dot.set_3d_properties([z])

        return _animate(self.fig, move_position, orbit, maneuver, speedup)

    @staticmethod
    def _xyz_coords(orbit, f):
        U, _, _ = uvw_from_elements(orbit.i, orbit.raan, orbit.arg_pe, f)
        pos = orbit_radius(orbit.a, orbit.e, f) * U
        pos /= kilo
        return pos

    def _plot_orbit(self, orbit, f1=0, f2=2 * pi, label=None):
        if f2 < f1:
            f2 += 2 * pi

        num_points = self.points_per_rad * (f2 - f1)
        f = np.linspace(f1, f2, int(num_points))

        pos = self._xyz_coords(orbit, f)
        x, y, z = pos[0, :], pos[1, :], pos[2, :]

        (line,) = self.axes.plot(x, y, z, "--", linewidth=1, label=label)
        _OrbitLine3D.from_line(line, orbit.body.mean_radius / kilo)

        self._append_coords_for_aspect(x, y, z)

    def _plot_position(self, orbit, f=None, propagated=False, label=None):
        if f is None:
            f = orbit.f

        pos = self._xyz_coords(orbit, f)
        x, y, z = pos[0], pos[1], pos[2]

        if propagated:
            if label is not None:
                raise TypeError("propagated flag sets label automatically")

            label = f"Propagated position {self.propagate_counter}"
            self.propagate_counter += 1

        (pos_dot,) = self.axes.plot([x], [y], [z], "o", label=label)
        _OrbitLine3D.from_line(pos_dot, orbit.body.mean_radius / kilo)

        return pos_dot

    def _plot_body(self, orbit):
        color = "#EBEBEB"
        if orbit.body.plot_color is not None:
            color = orbit.body.plot_color

        u = np.linspace(0, 2 * np.pi, 100)
        v = np.linspace(0, np.pi, 50)
        cx = orbit.body.mean_radius * np.outer(np.cos(u), np.sin(v))
        cy = orbit.body.mean_radius * np.outer(np.sin(u), np.sin(v))
        cz = orbit.body.mean_radius * np.outer(np.ones(np.size(u)), np.cos(v))
        cx, cy, cz = cx / kilo, cy / kilo, cz / kilo
        self.axes.plot_surface(
            cx,
            cy,
            cz,
            rstride=5,
            cstride=5,
            color=color,
            edgecolors="#ADADAD",
            shade=False,
        )

    def _append_coords_for_aspect(self, x, y, z):
        self._coords_x = np.append(self._coords_x, x)
        self._coords_y = np.append(self._coords_y, y)
        self._coords_z = np.append(self._coords_z, z)

    def _force_aspect(self):
        # Thanks to the following SO answer, we can make sure axes are equal
        # http://stackoverflow.com/a/13701747/2093785

        # Create cubic bounding box to simulate equal aspect ratio

        x = self._coords_x
        y = self._coords_y
        z = self._coords_z

        max_range = np.array(
            [x.max() - x.min(), y.max() - y.min(), z.max() - z.min()]
        ).max()
        Xb = 0.5 * max_range * np.mgrid[-1:2:2, -1:2:2, -1:2:2][0].flatten() + 0.5 * (
            x.max() + x.min()
        )
        Yb = 0.5 * max_range * np.mgrid[-1:2:2, -1:2:2, -1:2:2][1].flatten() + 0.5 * (
            y.max() + y.min()
        )
        Zb = 0.5 * max_range * np.mgrid[-1:2:2, -1:2:2, -1:2:2][2].flatten() + 0.5 * (
            z.max() + z.min()
        )

        for xb, yb, zb in zip(Xb, Yb, Zb):
            self.axes.plot([xb], [yb], [zb], "w")
