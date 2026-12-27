import unittest
from math import floor

import numpy.testing
from numpy import radians, sin
from scipy.constants import kilo, mega, pi

from orbital import KeplerianElements, Maneuver, earth
from orbital.maneuver import (
    ChangeApocenterBy,
    ChangePericenterBy,
    SetApocenterAltitudeTo,
    SetApocenterRadiusTo,
    SetPericenterAltitudeTo,
    SetPericenterHere,
    SetPericenterRadiusTo,
)
from orbital.utilities import Position, Velocity


class TestOperation(unittest.TestCase):
    def setUp(self):
        self.LEO = KeplerianElements.with_altitude(200 * kilo, body=earth)

    def test_set_apside_radii(self):
        set_apocenter = SetApocenterRadiusTo(7 * mega)

        self.LEO.propagate_anomaly_to(M=0)
        self.LEO.apply_maneuver(set_apocenter)
        self.assertAlmostEqual(
            self.LEO.apocenter_radius, set_apocenter.apocenter_radius
        )
        self.assertTrue(self.LEO.e > 0)

        set_pericenter = SetPericenterRadiusTo(6.8 * mega)
        self.LEO.propagate_anomaly_to(M=pi)
        self.LEO.apply_maneuver(set_pericenter)
        self.assertAlmostEqual(
            self.LEO.pericenter_radius, set_pericenter.pericenter_radius
        )
        self.assertAlmostEqual(
            self.LEO.apocenter_radius, set_apocenter.apocenter_radius
        )

    def test_set_apside_radii_velocity(self):
        set_apocenter = SetApocenterRadiusTo(7 * mega)

        self.LEO.propagate_anomaly_to(M=0)
        self.LEO.v += set_apocenter.velocity_delta(self.LEO)
        self.assertAlmostEqual(
            self.LEO.apocenter_radius, set_apocenter.apocenter_radius
        )
        self.assertTrue(self.LEO.e > 0)

        set_pericenter = SetPericenterRadiusTo(6.8 * mega)
        self.LEO.propagate_anomaly_to(M=pi)
        self.LEO.v += set_pericenter.velocity_delta(self.LEO)
        self.assertAlmostEqual(
            self.LEO.pericenter_radius, set_pericenter.pericenter_radius
        )
        self.assertAlmostEqual(
            self.LEO.apocenter_radius, set_apocenter.apocenter_radius
        )

    def test_set_apside_altitudes(self):
        set_apocenter = SetApocenterAltitudeTo(1000 * kilo)
        self.LEO.propagate_anomaly_to(M=0)
        self.LEO.apply_maneuver(set_apocenter)
        self.assertAlmostEqual(
            self.LEO.apocenter_radius,
            self.LEO.body.mean_radius + set_apocenter.apocenter_altitude,
        )
        self.assertTrue(self.LEO.e > 0)

        set_pericenter = SetPericenterAltitudeTo(150 * kilo)
        self.LEO.propagate_anomaly_to(M=pi)
        self.LEO.apply_maneuver(set_pericenter)
        self.assertAlmostEqual(
            self.LEO.pericenter_radius,
            self.LEO.body.mean_radius + set_pericenter.pericenter_altitude,
        )
        self.assertAlmostEqual(
            self.LEO.apocenter_radius,
            self.LEO.body.mean_radius + set_apocenter.apocenter_altitude,
        )

    def test_set_apside_altitudes_velocity(self):
        set_apocenter = SetApocenterAltitudeTo(1000 * kilo)
        self.LEO.propagate_anomaly_to(M=0)
        self.LEO.v += set_apocenter.velocity_delta(self.LEO)
        self.assertAlmostEqual(
            self.LEO.apocenter_radius,
            self.LEO.body.mean_radius + set_apocenter.apocenter_altitude,
        )
        self.assertTrue(self.LEO.e > 0)

        set_pericenter = SetPericenterAltitudeTo(150 * kilo)
        self.LEO.propagate_anomaly_to(M=pi)
        self.LEO.v += set_pericenter.velocity_delta(self.LEO)
        self.assertAlmostEqual(
            self.LEO.pericenter_radius,
            self.LEO.body.mean_radius + set_pericenter.pericenter_altitude,
        )
        self.assertAlmostEqual(
            self.LEO.apocenter_radius,
            self.LEO.body.mean_radius + set_apocenter.apocenter_altitude,
        )

    def test_change_apsides(self):
        set_apocenter = ChangeApocenterBy(20 * kilo)
        old_apocenter_radius = self.LEO.apocenter_radius
        self.LEO.propagate_anomaly_to(M=0)
        self.LEO.apply_maneuver(set_apocenter)
        self.assertAlmostEqual(
            old_apocenter_radius + set_apocenter.delta, self.LEO.apocenter_radius
        )

        set_pericenter = ChangePericenterBy(-20 * kilo)
        old_pericenter_radius = self.LEO.pericenter_radius
        self.LEO.propagate_anomaly_to(M=pi)
        self.LEO.apply_maneuver(set_pericenter)
        self.assertAlmostEqual(
            old_apocenter_radius + set_apocenter.delta, self.LEO.apocenter_radius
        )
        self.assertAlmostEqual(
            old_pericenter_radius + set_pericenter.delta, self.LEO.pericenter_radius
        )

    def test_change_apsides_velocity(self):
        set_apocenter = ChangeApocenterBy(20 * kilo)
        old_apocenter_radius = self.LEO.apocenter_radius
        self.LEO.propagate_anomaly_to(M=0)
        self.LEO.v += set_apocenter.velocity_delta(self.LEO)
        self.assertAlmostEqual(
            old_apocenter_radius + set_apocenter.delta, self.LEO.apocenter_radius
        )

        set_pericenter = ChangePericenterBy(-20 * kilo)
        old_pericenter_radius = self.LEO.pericenter_radius
        self.LEO.propagate_anomaly_to(M=pi)
        self.LEO.v += set_pericenter.velocity_delta(self.LEO)
        self.assertAlmostEqual(
            old_apocenter_radius + set_apocenter.delta, self.LEO.apocenter_radius
        )
        self.assertAlmostEqual(
            old_pericenter_radius + set_pericenter.delta, self.LEO.pericenter_radius
        )

    def test_propagation(self):
        self.LEO.propagate_anomaly_by(M=4 * pi)
        self.assertEqual(self.LEO.t, self.LEO.T * 2)
        self.LEO.propagate_anomaly_by(f=4 * pi)
        self.assertEqual(self.LEO.t, self.LEO.T * 4)
        self.LEO.propagate_anomaly_by(E=4 * pi)
        self.assertEqual(self.LEO.t, self.LEO.T * 6)

        self.LEO.propagate_anomaly_to(M=pi)
        self.assertAlmostEqual(self.LEO.t, self.LEO.T * 6.5)
        self.LEO.propagate_anomaly_to(f=2 * pi)
        self.assertAlmostEqual(self.LEO.t, self.LEO.T * 7)
        self.LEO.propagate_anomaly_to(E=pi)
        self.assertAlmostEqual(self.LEO.t, self.LEO.T * 7.5)

    def test_propagation_by_anomaly_of_eccentric_orbit(self):
        for start in (0, 1, pi, 5):
            for delta in (0, 1, 4, 2 * pi + 1, -1):
                for anomaly in ("M", "E", "f"):
                    orbit = KeplerianElements(a=20 * mega, e=0.5, body=earth)
                    orbit.propagate_anomaly_to(**{anomaly: start})
                    old_time = orbit.t
                    orbit.propagate_anomaly_by(**{anomaly: delta})
                    change = getattr(orbit, anomaly) - start - delta
                    self.assertAlmostEqual(sin(change / 2), 0)

                    # Check that the elapsed time includes the right number of
                    # whole orbits.
                    orbits = (orbit.t - old_time) / orbit.T
                    self.assertEqual(floor(orbits), floor(delta / (2 * pi)))

    def test_set_pericenter_here(self):
        self.LEO.propagate_anomaly_to(M=radians(135))
        old_position = self.LEO.r
        old_time = self.LEO.t
        set_pericenter = SetPericenterHere()
        self.LEO.apply_maneuver(set_pericenter)
        self.assertAlmostEqual(old_position.x, self.LEO.r.x)
        self.assertAlmostEqual(old_position.y, self.LEO.r.y)
        self.assertAlmostEqual(old_position.z, self.LEO.r.z)
        self.assertAlmostEqual(old_time, self.LEO.t)

    def test_set_pericenter_here_with_arg_pe(self):
        orbit = KeplerianElements(
            a=7 * mega, i=radians(28.5), arg_pe=radians(60), body=earth
        )
        orbit.propagate_anomaly_to(M=radians(135))
        old_position = orbit.r
        orbit.apply_maneuver(SetPericenterHere())
        self.assertAlmostEqual(orbit.arg_pe, radians(195))
        numpy.testing.assert_almost_equal(orbit.r, old_position)

        # Advancing by one period recomputes M from M0 and must return here.
        orbit.t += orbit.T
        numpy.testing.assert_almost_equal(orbit.r, old_position)


class TestManeuver(unittest.TestCase):
    def test_change_apocenter_inclined(self):
        # The burn is at periapsis, where rounding errors in the true anomaly
        # could move the orbit enough for setting the velocity to fail.
        orbit = KeplerianElements(
            a=7 * mega, e=0.01, i=radians(28.5), arg_pe=radians(60), body=earth
        )
        old_apocenter_radius = orbit.apocenter_radius
        old_pericenter_radius = orbit.pericenter_radius

        orbit.apply_maneuver(Maneuver.change_apocenter_by(100 * kilo))
        self.assertAlmostEqual(
            orbit.apocenter_radius, old_apocenter_radius + 100 * kilo
        )
        self.assertAlmostEqual(orbit.pericenter_radius, old_pericenter_radius)
        self.assertAlmostEqual(orbit.i, radians(28.5))
        self.assertAlmostEqual(orbit.arg_pe, radians(60))

    def test_change_apsides_at_apsides(self):
        # The burn is at the current position, but a rounding error in the true
        # anomaly can put that slightly behind the orbit.
        # At periapsis.
        R = Position(4000000, 7000000, 0)
        V = Velocity(-8050, 4600, 0)
        orbit = KeplerianElements.from_state_vector(R, V, body=earth)
        orbit.apply_maneuver(Maneuver.change_apocenter_by(100 * kilo))
        self.assertAlmostEqual(orbit.t, 0.0)

        # At apoapsis.
        R = Position(5000000, 6000000, 0)
        V = Velocity(-5400, 4500, 0)
        orbit = KeplerianElements.from_state_vector(R, V, body=earth)
        orbit.apply_maneuver(Maneuver.change_pericenter_by(100 * kilo))
        self.assertAlmostEqual(orbit.t, 0.0)
