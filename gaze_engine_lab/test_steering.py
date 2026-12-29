import unittest

import numpy as np

from .steering import Steering


SCREEN = (1920, 1080)
ORIGIN = (1.24, -0.37)
RATES = (7.5, 10, 15, 30)


class SteeringTests(unittest.TestCase):
    def test_one_bad_center_frame_does_not_suppress_upward_reach(self):
        s = Steering(SCREEN,(.5,.5),speed=.5)
        s.hold_radius = 90
        s.tune_vertical([.34]*7,[.78]*7,[.5]*6+[.68])
        self.assertAlmostEqual(s.vertical_gains[0],1.75)
        self.assertAlmostEqual(s.vertical_gains[1],1.)
        for i in range(40):
            s.update(i*.09,(.5,.34))
        self.assertLessEqual(abs(s.position[1]-.22)*SCREEN[1],36)

    def test_follow_stops_at_each_target_and_ignores_short_excursions(self):
        from .pilot import TARGETS
        for rate in RATES:
            s = Steering(SCREEN,(.5,.5),speed=.5)
            s.hold_radius = 90
            now = 0.
            for target in TARGETS:
                for _ in range(round(4*rate)):
                    now += 1/rate
                    s.update(now,target)
                self.assertEqual(s.state,"Центр")
                self.assertLess(np.linalg.norm((s.position-target)*SCREEN),70)
                parked = s.position
                for shift in [(80,0),(-78,0),(0,78),(0,-78),(500,0),(0,0)]:
                    now += 1/rate
                    s.update(now,parked+np.array(shift)/SCREEN)
                    np.testing.assert_array_equal(s.position,parked)

    def test_follow_does_not_resume_on_one_frame_after_loss(self):
        s = Steering(SCREEN,(.5,.5))
        s.hold_radius = 90
        s.update(1,(.9,.9))
        s.update(1.11,(.9,.9))
        s.update(1.21,None)
        frozen = s.position
        s.update(1.31,(.9,.9))
        np.testing.assert_array_equal(s.tick(1.4),frozen)
        self.assertEqual(s.state,"Проверка")

    def setUp(self):
        self.start = (0.32, 0.62)
        self.steering = Steering(SCREEN, ORIGIN, self.start)

    def update(self, t, dx=0, dy=0):
        return self.steering.update(t, (ORIGIN[0] + dx, ORIGIN[1] + dy))

    def test_invalid_or_noisy_vertical_measurement_does_not_amplify(self):
        self.steering.tune_vertical([ORIGIN[1]+.2]*7, [ORIGIN[1]-.1]*7)
        self.assertEqual(self.steering.vertical_gains,(1.,1.))
        self.steering.tune_vertical([float("nan")]*8, ORIGIN[1]+np.array([.01,.03,.10,.21,.23]))
        self.assertEqual(self.steering.vertical_gains,(1.,1.))
        jitter = ORIGIN[1]+np.array([-.08,.08,0,.08,-.08,.04,0])
        self.steering.tune_vertical([ORIGIN[1]-.12]*7,[ORIGIN[1]+.1]*7,jitter)
        self.assertLessEqual(max(self.steering.vertical_gains),1.01)
        for i in range(10):
            self.update(i*.1,dy=.08)
        np.testing.assert_allclose(self.steering.position,self.start)

    def test_biased_noisy_center_never_drifts(self):
        rng = np.random.default_rng(9071)
        for rate in RATES:
            with self.subTest(rate=rate):
                steering = Steering(SCREEN, ORIGIN, self.start)
                for i in range(int(10 * rate)):
                    t = i / rate
                    noise = rng.uniform((-0.070, -0.115), (0.070, 0.115))
                    steering.update(t, ORIGIN + noise)
                    np.testing.assert_array_equal(steering.velocity, (0, 0))
                    np.testing.assert_array_equal(steering.tick(t + 0.02), self.start)
                self.assertEqual(steering.state, "Центр")

    def test_coarse_and_fine_steering_and_axis_sensitivity(self):
        # A fine horizontal deflection is below the noisier vertical enter zone.
        for t in (0.0, 0.1, 0.2):
            self.update(t, 0.095, 0.095)
        fine = self.steering.velocity
        self.assertAlmostEqual(fine[1], 0)
        self.assertGreater(fine[0] * SCREEN[0], 10)
        self.assertLess(fine[0] * SCREEN[0], 80)
        self.assertGreater(self.steering.position[0], self.start[0])

        self.update(0.3, 0.30, -0.32)
        np.testing.assert_array_equal(self.steering.velocity, (0, 0))
        self.assertEqual(self.steering.state, "Проверка")
        self.update(0.4, 0.29, -0.33)
        coarse = self.steering.velocity * SCREEN
        self.assertGreater(coarse[0], 10 * fine[0] * SCREEN[0])
        self.assertLess(coarse[1], -700)
        self.assertLessEqual(np.linalg.norm(coarse), 1.10 * min(SCREEN))

    def test_hysteresis_around_horizontal_threshold(self):
        for t in (0.0, 0.1):
            self.update(t, 0.065)
            self.assertEqual(self.steering.velocity[0], 0)
        for t in (0.2, 0.3):
            self.update(t, 0.095)
        self.assertGreater(self.steering.velocity[0], 0)
        for t in (0.4, 0.5):
            self.update(t, 0.065)
            self.assertGreater(self.steering.velocity[0], 0)
        self.update(0.6, 0.045)
        stopped = self.steering.position
        for t in (0.7, 0.8):
            np.testing.assert_array_equal(self.update(t, 0.065), stopped)
            np.testing.assert_array_equal(self.steering.velocity, (0, 0))

    def test_motion_switches_then_stops_on_first_center_sample_at_each_rate(self):
        for rate in RATES:
            with self.subTest(rate=rate):
                self.setUp()
                dt = 1 / rate
                self.update(0)
                self.update(dt, 0.27, -0.23)
                np.testing.assert_array_equal(self.steering.velocity, (0, 0))
                for i in range(2, 5):
                    self.update(i * dt, 0.27, -0.23)
                moving = self.steering.velocity
                self.assertGreater(moving[0], 0.2)
                self.assertLess(moving[1], -0.2)
                before_stop = self.steering.position
                stopped = self.update(5 * dt, 0.022, -0.040)
                np.testing.assert_allclose(stopped - before_stop, moving * dt)
                np.testing.assert_array_equal(self.steering.velocity, (0, 0))
                np.testing.assert_array_equal(self.steering.tick(5.5 * dt), stopped)
                np.testing.assert_array_equal(self.update(6 * dt), stopped)
                self.assertEqual(self.steering.state, "Центр")

    def test_integration_is_independent_of_tick_cadence_and_similar_across_rates(self):
        distances = []
        for rate in RATES:
            dt = 1 / rate
            update_only = Steering(SCREEN, ORIGIN, self.start)
            with_ticks = Steering(SCREEN, ORIGIN, self.start)
            for i in range(int(1.6 * rate) + 1):
                t = i * dt
                gaze = (ORIGIN[0] + 0.18, ORIGIN[1] - 0.145)
                if i:
                    for j in range(1, 5):
                        with_ticks.tick((i - 1 + j / 5) * dt)
                update_only.update(t, gaze)
                with_ticks.update(t, gaze)
                np.testing.assert_allclose(with_ticks.position, update_only.position)
            distances.append(update_only.position - self.start)
        distances = np.array(distances)
        self.assertTrue(np.all(distances[:, 0] > 0.20))
        self.assertTrue(np.all(distances[:, 1] < -0.10))
        self.assertTrue(np.all(np.ptp(distances, axis=0) < (0.012, 0.008)))

    def test_isolated_and_alternating_outliers_do_not_move_from_rest(self):
        for rate in RATES:
            with self.subTest(rate=rate):
                self.setUp()
                self.update(0)
                for i in range(1, 31):
                    # Then alternate two different magnitudes in the same direction.
                    dx = (0.46 if i % 2 else -0.40) if i < 16 else (
                        0.47 if i % 2 else 0.18
                    )
                    dy = 0.49 if i % 2 else -0.47
                    np.testing.assert_array_equal(self.update(i / rate, dx, dy), self.start)
                    np.testing.assert_array_equal(self.steering.velocity, (0, 0))
                np.testing.assert_array_equal(self.update(31 / rate), self.start)

    def test_two_frame_spike_at_30_hz_is_too_short_to_steer(self):
        self.update(0)
        for i in (1, 2):
            np.testing.assert_array_equal(self.update(i / 30, 0.27, -0.26), self.start)
            np.testing.assert_array_equal(self.steering.velocity, (0, 0))
        np.testing.assert_array_equal(self.update(3 / 30), self.start)

    def test_outlier_while_moving_pauses_until_a_coherent_direction_returns(self):
        for t in (0.0, 0.1, 0.2):
            self.update(t, 0.19)
        self.assertGreater(self.steering.velocity[0], 0)
        paused = self.update(0.3, -0.48)
        for i in range(4, 12):
            dx = 0.19 if i % 2 == 0 else -0.48
            np.testing.assert_array_equal(self.update(i / 10, dx), paused)
            np.testing.assert_array_equal(self.steering.velocity, (0, 0))
        self.update(1.2, -0.46)
        self.assertLess(self.steering.velocity[0], 0)
        self.assertLess(self.steering.tick(1.25)[0], paused[0])

    def test_explicit_and_sustained_tracking_loss_clear_pending_motion(self):
        self.update(0.0, 0.31)
        self.update(0.1, 0.31)
        self.assertGreater(self.steering.velocity[0], 0)
        stopped = self.steering.tick(0.2)
        for t, invalid in ((0.2, None), (0.3, [np.nan, 0]), (0.4, [0]), (3, None)):
            np.testing.assert_array_equal(self.steering.update(t, invalid), stopped)
            self.assertEqual(self.steering.state, "Нет взгляда")
            np.testing.assert_array_equal(self.steering.velocity, (0, 0))
        np.testing.assert_array_equal(self.steering.tick(5), stopped)
        self.update(5.1, 0.31)
        self.steering.update(5.2, None)
        self.update(5.3, 0.31)
        np.testing.assert_array_equal(self.steering.tick(5.35), stopped)
        self.update(5.4, 0.31)
        self.assertGreater(self.steering.tick(5.45)[0], stopped[0])

    def test_stale_timeout_caps_travel_even_if_ticks_pause(self):
        late_tick = Steering(SCREEN, ORIGIN, self.start)
        for t in (0.0, 0.13):
            self.update(t, 0.25)
            late_tick.update(t, (ORIGIN[0] + 0.25, ORIGIN[1]))
        velocity = self.steering.velocity
        position = self.steering.position
        for t in np.arange(0.14, 0.50, 0.01):
            self.steering.tick(t)
        stopped = late_tick.tick(9)
        np.testing.assert_allclose(stopped, position + velocity * 0.19)
        np.testing.assert_allclose(stopped, self.steering.position)
        np.testing.assert_array_equal(late_tick.velocity, (0, 0))
        self.assertEqual(late_tick.state, "Нет взгляда")
        np.testing.assert_array_equal(late_tick.tick(10), stopped)

    def test_recenter_stops_without_moving_and_clears_previous_origin(self):
        self.update(0.0, 0.28)
        self.update(0.1, 0.28)
        stopped = self.steering.tick(0.16)
        self.steering.recenter((-0.61, 1.15))
        np.testing.assert_array_equal(self.steering.velocity, (0, 0))
        np.testing.assert_array_equal(self.steering.position, stopped)
        np.testing.assert_array_equal(self.update(0.15, 0.28), stopped)
        self.assertEqual(self.steering.state, "Ожидание")
        for t in (0.2, 0.3):
            self.steering.update(t, (-0.61, 1.15))
        np.testing.assert_array_equal(self.steering.tick(0.4), stopped)
        self.assertEqual(self.steering.state, "Центр")

    def test_delayed_frames_and_nonmonotonic_updates(self):
        self.steering.tick(1.0)
        self.update(0.96, 0.24)
        self.steering.tick(1.1)
        self.update(1.06, 0.24)
        velocity = self.steering.velocity
        self.assertGreater(velocity[0], 0)
        np.testing.assert_array_equal(self.steering.position, self.start)
        for t in (1.06, 1.03, float("nan")):
            self.steering.update(t, None)
            np.testing.assert_array_equal(self.steering.velocity, velocity)
        np.testing.assert_array_equal(self.steering.tick(1.05), self.start)
        np.testing.assert_allclose(self.steering.tick(1.15), self.start + 0.05 * velocity)
        self.steering.tick(2)
        stopped = self.steering.position
        self.update(1.25, 0.24)
        np.testing.assert_array_equal(self.steering.tick(2.05), stopped)
        self.assertEqual(self.steering.state, "Нет взгляда")

    def test_edges_clip_position_only_and_reverse_without_windup(self):
        self.steering = Steering(SCREEN, ORIGIN, (0.99, 0.01))
        self.update(0.0, 0.50, -0.60)
        self.update(0.1, 0.50, -0.60)
        np.testing.assert_array_equal(self.steering.tick(0.16), (1, 0))
        np.testing.assert_array_equal(self.steering.velocity, (0, 0))
        self.assertEqual(self.steering.state, "Край")
        self.update(0.2, -0.40, 0.48)
        self.update(0.3, -0.40, 0.48)
        reversed_position = self.steering.tick(0.35)
        self.assertLess(reversed_position[0], 1)
        self.assertGreater(reversed_position[1], 0)

    def test_snapshots_and_invalid_geometry(self):
        self.steering.position.fill(0)
        self.steering.velocity.fill(1)
        self.update(0).fill(1)
        self.steering.tick(0.1).fill(1)
        np.testing.assert_array_equal(self.steering.position, self.start)
        np.testing.assert_array_equal(self.steering.velocity, (0, 0))
        for screen, origin in (((0, 1), ORIGIN), (SCREEN, (0, np.inf))):
            with self.assertRaises(ValueError):
                Steering(screen, origin)


if __name__ == "__main__":
    unittest.main()
