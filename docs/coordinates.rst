*****************
Coordinate System
*****************

Orbital represents positions and velocities in a body-centered, right-handed inertial
frame. The origin sits at the center of the central body, and the axes remain fixed
rather than rotating with it:

* The *xy* plane is the reference plane from which inclination is measured.
* The *x* axis defines the reference direction. Right ascension of the ascending node
  is measured from the *x* axis toward the *y* axis.
* The *z* axis is perpendicular to the *xy* plane. Viewed from *+z*, an orbit with zero
  inclination moves counterclockwise.

For Earth, the *xy* plane is conventionally the equator and the *x* axis points toward
the vernal equinox. Orbital treats this only as a convention and does not enforce it.

Reference Frames
================

Orbital never converts between reference frames. An orbit's position and velocity always
stay in the same frame as the elements or state vector used to create it.

:meth:`KeplerianElements.from_tle() <orbital.elements.KeplerianElements.from_tle>`
produces orbits in the True Equator, Mean Equinox (TEME) frame, because it obtains the
initial position and velocity from SGP4. TEME is distinct from J2000/EME2000 and GCRS.

.. note::

   The default ``ref_epoch`` is the J2000 epoch, which is only a point in time: it marks
   when the mean anomaly equals ``M0``. It does not indicate that the orbit is in the
   J2000 reference frame.

Plotting Axes
=============

3D plots (``plot3d()``) use the inertial *x*, *y*, and *z* axes described above. 2D
plots (``plot()`` and ``plot2d()``) instead show the plane of the orbit in perifocal
coordinates, with the *p* axis pointing toward periapsis and the *q* axis 90 degrees
ahead of it in the direction of motion.
