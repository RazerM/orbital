**********
Change Log
**********

.. towncrier-draft-entries::

   Unreleased

.. towncrier release notes start

`0.8.0 <https://github.com/RazerM/orbital/releases/tag/0.8.0>`_ - 2026-12-28
----------------------------------------------------------------------------

Added
~~~~~

- Animation of maneuvers in ``plot()``, ``plot2d()``, ``plot3d()``, ``Plotter2D.animate()``, and ``Plotter3D.animate()``, showing one orbit before the maneuver, the maneuver itself, and one orbit after. (`#9 <https://github.com/RazerM/orbital/issues/9>`_)
- Support for Python 3.11 to 3.15. (`#55 <https://github.com/RazerM/orbital/issues/55>`_)
- :attr:`~orbital.elements.KeplerianElements.apocenter_altitude` and :attr:`~orbital.elements.KeplerianElements.pericenter_altitude` properties.
  Names specific to the body work too, such as ``apogee_altitude`` and ``perigee_altitude`` for Earth.


Removed
~~~~~~~

- ``orbital.__version__``, ``__author__``, ``__license__`` and ``__description__``.
  Use :mod:`importlib.metadata` instead. (`#42 <https://github.com/RazerM/orbital/issues/42>`_)
- Support for Python 3.10 and older, including Python 2.7. (`#55 <https://github.com/RazerM/orbital/issues/55>`_)


Fixed
~~~~~

- Animations created with ``plot()``, ``plot2d()``, or ``plot3d()`` now play even if you do not save the return value. (`#2 <https://github.com/RazerM/orbital/issues/2>`_)
- :meth:`KeplerianElements.from_state_vector() <orbital.elements.KeplerianElements.from_state_vector>` and :meth:`KeplerianElements.from_tle() <orbital.elements.KeplerianElements.from_tle>` no longer fail for some valid orbits. (`#4 <https://github.com/RazerM/orbital/issues/4>`_)
- ``orbital.utilities.Anomaly.M()`` now returns the correct value for an anomaly created from a true anomaly. (`#12 <https://github.com/RazerM/orbital/issues/12>`_)
- Fixed plotting with newer versions of NumPy. (`#22 <https://github.com/RazerM/orbital/issues/22>`_)
- :meth:`KeplerianElements.from_state_vector() <orbital.elements.KeplerianElements.from_state_vector>` and ``elements_from_state_vector()`` now return the correct angles for circular and non-inclined orbits. (`#25 <https://github.com/RazerM/orbital/issues/25>`_)
- Fixed 3D plots drawing the central body in front of the near side of the orbit and satellite marker. (`#27 <https://github.com/RazerM/orbital/issues/27>`_)
- Fixed importing ``orbital`` with Represent 2.0 and later. (`#28 <https://github.com/RazerM/orbital/issues/28>`_)
- Fixed syntax warnings when importing ``orbital`` with newer versions of Python. (`#32 <https://github.com/RazerM/orbital/issues/32>`_)
- Fixed 2D animations with newer versions of Matplotlib. (`#33 <https://github.com/RazerM/orbital/issues/33>`_)
- Fixed setting :attr:`KeplerianElements.E <orbital.elements.KeplerianElements.E>` to a negative value or more than 2π. (`#37 <https://github.com/RazerM/orbital/issues/37>`_)
- Setting :attr:`KeplerianElements.v <orbital.elements.KeplerianElements.v>` to escape velocity or faster now raises an error instead of giving an invalid orbit. (`#60 <https://github.com/RazerM/orbital/issues/60>`_)
- Fixed setting :attr:`KeplerianElements.v <orbital.elements.KeplerianElements.v>` for large orbits, such as those around the Sun. (`#60 <https://github.com/RazerM/orbital/issues/60>`_)
- Fixed :mod:`maneuvers <orbital.maneuver>` happening one orbit late when the orbit is already in the right position. (`#60 <https://github.com/RazerM/orbital/issues/60>`_)
- Fixed :mod:`maneuvers <orbital.maneuver>` failing for many orbits. (`#60 <https://github.com/RazerM/orbital/issues/60>`_)
- Fixed :meth:`KeplerianElements.propagate_anomaly_by() <orbital.elements.KeplerianElements.propagate_anomaly_by>` and ``PropagateAnomalyBy`` advancing by the wrong amount for true or eccentric anomaly on eccentric orbits. (`#63 <https://github.com/RazerM/orbital/issues/63>`_)
- Fixed maneuver plots omitting the transfer arc after ``SetPericenterAltitudeTo`` or ``ChangePericenterBy`` when followed by another propagation. (`#63 <https://github.com/RazerM/orbital/issues/63>`_)
- Fixed ``SetPericenterHere`` and Hohmann transfer maneuvers moving the satellite when applied to a circular orbit with a nonzero ``arg_pe`` or when changing ``t`` or ``epoch`` afterward. (`#63 <https://github.com/RazerM/orbital/issues/63>`_)
- Fixed 2D maneuver plots drawing orbits and positions at the wrong angle when a maneuver changes the argument of periapsis, such as when circularizing an orbit. (`#65 <https://github.com/RazerM/orbital/issues/65>`_)
- :meth:`KeplerianElements.propagate_anomaly_to() <orbital.elements.KeplerianElements.propagate_anomaly_to>` and ``PropagateAnomalyTo`` now always advance to the next occurrence of the given anomaly, less than one orbit ahead, wrapping angles outside 0 to 2π (so 2π from 0 stays put).
  Previously, a mean or eccentric anomaly outside 0 to 2π could go backwards or advance by one or more full orbits; use :meth:`KeplerianElements.propagate_anomaly_by() <orbital.elements.KeplerianElements.propagate_anomaly_by>` or ``PropagateAnomalyBy`` to go round whole orbits. (`#70 <https://github.com/RazerM/orbital/issues/70>`_)
- Plotting a maneuver or calling an operation's ``velocity_delta()`` no longer replaces ``orbit.body`` with a copy, so checks like ``orbit.body is earth`` remain ``True``. (`#71 <https://github.com/RazerM/orbital/issues/71>`_)
- The orbit is now restored if an error occurs during plotting, ``velocity_delta()``, or a :func:`saved_state() <orbital.utilities.saved_state>` block. (`#71 <https://github.com/RazerM/orbital/issues/71>`_)
- ``Circularise()`` now lowers the apocenter when applied at pericenter, instead of moving the satellite to the apocenter radius. Otherwise it still raises the pericenter, and passing ``raise_pericenter=True`` or ``False`` works as before. (`#72 <https://github.com/RazerM/orbital/issues/72>`_)
- Fixed :meth:`Maneuver.hohmann_transfer_to_radius() <orbital.maneuver.Maneuver.hohmann_transfer_to_radius>` and :meth:`Maneuver.hohmann_transfer_to_altitude() <orbital.maneuver.Maneuver.hohmann_transfer_to_altitude>` silently doing nothing when the target orbit is lower than the initial orbit. (`#72 <https://github.com/RazerM/orbital/issues/72>`_)
- Fixed ``SetInclinationTo.velocity_delta()`` and ``ChangeInclinationBy.velocity_delta()`` returning the ascending-node burn when the orbit is at the descending node.
  They also no longer emit a spurious ``OrbitalWarning``. (`#73 <https://github.com/RazerM/orbital/issues/73>`_)
- :meth:`KeplerianElements.from_tle() <orbital.elements.KeplerianElements.from_tle>` now raises ``ValueError`` with SGP4's error message when SGP4 reports an error (such as a decayed satellite) instead of returning a meaningless orbit. (`#74 <https://github.com/RazerM/orbital/issues/74>`_)
- Fixed maneuver plots sometimes omitting the orbit after a burn at pericenter when followed by one full orbit. (`#75 <https://github.com/RazerM/orbital/issues/75>`_)
- Fixed maneuver plots drawing only the final partial orbit after a burn at an apsis when followed by a coast of more than one orbit. (`#75 <https://github.com/RazerM/orbital/issues/75>`_)
- Fixed maneuver plots starting the arc on the wrong side of the body when a burn swaps the apsides (setting apocenter below the old pericenter, or pericenter above the old apocenter). (`#75 <https://github.com/RazerM/orbital/issues/75>`_)
- Fixed 3D plots flattening the z axis, so orbits and the central body now use the same scale along all three axes. (`#75 <https://github.com/RazerM/orbital/issues/75>`_)
