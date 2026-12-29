import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PyQt6.QtCore import Qt

from . import directional
from .blink import Blink, aperture


RATES = (8, 10)
OPEN = (1.0, 1.0)
CLOSED = (0.2, 0.2)
BLINK_DURATION = 0.5
SCREEN = (1920, 1080)
CENTER = (0.0, 0.0, 1.0, 1.0)


def frame_count(rate, seconds):
    return int(np.ceil(rate * seconds))


def landmarks(vertical, spread):
    points = np.zeros((478, 2), dtype=float)
    for indices, x0, x1 in (
        ((33, 133, 159, 145, 158, 153), 0.30, 0.40),
        ((362, 263, 386, 374, 385, 380), 0.60, 0.70),
    ):
        a, b, c, d, e, f = indices
        middle = (x0 + x1) / 2
        points[a] = (x0, 0.5)
        points[b] = (x1, 0.5)
        points[c] = (middle - 0.01, 0.5 - vertical)
        points[d] = (middle - 0.01, 0.5 + vertical)
        points[e] = (middle + 0.01, 0.5 - spread)
        points[f] = (middle + 0.01, 0.5 + spread)
    return points


class ApertureTests(unittest.TestCase):
    def test_synthetic_open_and_closed_eyes(self):
        shape = (480, 640)
        opened = aperture(landmarks(0.04, 0.025), shape)
        closed = aperture(landmarks(0.002, 0.002), shape)
        self.assertEqual(len(opened), 2)
        self.assertEqual(len(closed), 2)
        self.assertGreater(min(opened), 0.4)
        self.assertLess(max(closed), 0.05)
        self.assertTrue(np.isfinite(opened).all())

    def test_rejects_missing_short_degenerate_and_nonfinite_points(self):
        shape = (480, 640)
        self.assertIsNone(aperture(None, shape))
        self.assertIsNone(aperture(np.zeros((387, 2)), shape))
        degenerate = landmarks(0.04, 0.025)
        for indices in ((33, 133, 159, 145, 158, 153),
                        (362, 263, 386, 374, 385, 380)):
            degenerate[indices[1]] = degenerate[indices[0]]
        self.assertIsNone(aperture(degenerate, shape))
        broken = landmarks(0.04, 0.025)
        broken[159] = np.nan
        self.assertIsNone(aperture(broken, shape))


class BlinkTests(unittest.TestCase):
    def test_short_blink_does_not_click(self):
        for rate in RATES:
            with self.subTest(rate=rate):
                dt = 1 / rate
                blink = Blink(BLINK_DURATION)
                t = 0.0
                for _ in range(frame_count(rate, 0.4) + 1):
                    t += dt
                    self.assertFalse(blink.update(t, OPEN, True))
                for _ in range(2):
                    t += dt
                    self.assertFalse(blink.update(t, CLOSED, True))
                t += dt
                self.assertFalse(blink.update(t, OPEN, True))

    def test_long_blink_clicks_once_and_requires_new_cycle(self):
        for rate in RATES:
            with self.subTest(rate=rate):
                dt = 1 / rate
                blink = Blink(BLINK_DURATION)
                t = 0.0
                for _ in range(frame_count(rate, 0.4) + 1):
                    t += dt
                    self.assertFalse(blink.update(t, OPEN, True))
                for _ in range(frame_count(rate, BLINK_DURATION) + 2):
                    t += dt
                    self.assertFalse(blink.update(t, CLOSED, True))
                t += dt
                self.assertTrue(blink.update(t, OPEN, True))
                for _ in range(3):
                    t += dt
                    self.assertFalse(blink.update(t, OPEN, True))
                # No new click without a fresh ~0.4 s open period.
                for _ in range(frame_count(rate, BLINK_DURATION) + 2):
                    t += dt
                    self.assertFalse(blink.update(t, CLOSED, True))
                t += dt
                self.assertFalse(blink.update(t, OPEN, True))

    def test_not_ready_and_zero_duration_never_click(self):
        for ready, duration in ((False, BLINK_DURATION), (True, 0)):
            with self.subTest(ready=ready, duration=duration):
                blink = Blink(duration)
                t = 0.0
                for _ in range(5):
                    t += 0.1
                    self.assertFalse(blink.update(t, OPEN, True))
                for _ in range(6):
                    t += 0.1
                    self.assertFalse(blink.update(t, CLOSED, True))
                t += 0.1
                self.assertFalse(blink.update(t, OPEN, ready))


class DriveTests(unittest.TestCase):
    def test_click_survives_a_queued_open_center_frame_only(self):
        for gaze,expected in [((0.,0.),True),((.3,0.),False)]:
            drive = self.new_drive()
            t = self.steps(drive,self.now,10,7)
            t = self.steps(drive,t,10,7,aperture=CLOSED)
            t = self.steps(drive,t,10,1)
            self.assertIsNotNone(drive.pending)
            self.steps(drive,t,10,1,gaze=gaze)
            self.assertEqual(drive.take_click(self.now),expected)
            self.assertFalse(drive.take_click(self.now))

    def setUp(self):
        self.now = 100.0
        patcher = patch.object(directional, "monotonic", lambda: self.now)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.model = {
            "center": np.zeros(2),
            "weights": np.eye(2),
            "offset": np.zeros(2),
        }

    def new_drive(self, duration=BLINK_DURATION):
        self.now = 100.0
        drive = directional.Drive(
            self.model, SCREEN, np.array(CENTER), speed=1.0, duration=duration
        )
        drive.start((0.5, 0.5))
        return drive

    def sample(self, t, gaze=(0.0, 0.0), aperture=OPEN, geometry=(0.1, 0.2)):
        features = None if gaze is None else np.asarray(gaze, dtype=float)
        geom = None if geometry is None else np.asarray(geometry, dtype=float)
        return SimpleNamespace(
            t=t,
            features=features,
            aperture=None if aperture is None else tuple(aperture),
            obs=SimpleNamespace(features=geom),
        )

    def steps(self, drive, t, rate, count, **kwargs):
        dt = 1 / rate
        for _ in range(count):
            t += dt
            self.now = t
            drive.consume(self.sample(t, **kwargs))
            drive.tick(t)
        return t

    def test_short_blink_does_not_click(self):
        for rate in RATES:
            with self.subTest(rate=rate):
                drive = self.new_drive()
                t = self.steps(drive, self.now, rate, frame_count(rate, 0.6))
                self.assertEqual(drive.steer.state, "Центр")
                self.assertTrue(drive.ready)
                t = self.steps(drive, t, rate, 2, aperture=CLOSED)
                self.assertIsNone(drive.pending)
                t = self.steps(drive, t, rate, 1, aperture=OPEN)
                self.assertIsNone(drive.pending)
                self.assertFalse(drive.take_click(self.now))

    def test_long_blink_yields_exactly_one_click(self):
        for rate in RATES:
            with self.subTest(rate=rate):
                drive = self.new_drive()
                t = self.steps(drive, self.now, rate, frame_count(rate, 0.6))
                self.assertTrue(drive.ready)
                t = self.steps(
                    drive, t, rate,
                    frame_count(rate, BLINK_DURATION) + 2,
                    aperture=CLOSED,
                )
                self.assertIsNone(drive.pending)
                t = self.steps(drive, t, rate, 1, aperture=OPEN)
                self.assertIsNotNone(drive.pending)
                self.assertTrue(drive.take_click(self.now))
                self.assertFalse(drive.take_click(self.now))
                self.assertIsNone(drive.pending)
                t = self.steps(drive, t, rate, 3, aperture=OPEN)
                self.assertIsNone(drive.pending)
                self.assertFalse(drive.take_click(self.now))

    def test_movement_then_return_to_center_and_click(self):
        for rate in RATES:
            with self.subTest(rate=rate):
                drive = self.new_drive()
                t = self.steps(drive, self.now, rate, frame_count(rate, 0.6))
                np.testing.assert_allclose(drive.tick(self.now), (0.5, 0.5))

                t = self.steps(
                    drive, t, rate, frame_count(rate, 1.0), gaze=(0.25, 0.0)
                )
                self.assertEqual(drive.steer.state, "Движение")
                self.assertTrue(drive.moving)
                self.assertFalse(drive.ready)
                moved = drive.tick(self.now).copy()
                self.assertGreater(moved[0], 0.68)
                self.assertAlmostEqual(moved[1], 0.5)
                self.assertLess(moved[0], 1.0)

                # A long blink while the pointer is moving must not click.
                t = self.steps(
                    drive, t, rate,
                    frame_count(rate, BLINK_DURATION) + 2,
                    gaze=(0.25, 0.0), aperture=CLOSED,
                )
                t = self.steps(
                    drive, t, rate, 1, gaze=(0.25, 0.0), aperture=OPEN
                )
                self.assertIsNone(drive.pending)
                self.assertFalse(drive.take_click(self.now))

                # First valid look at the center stops the pointer.
                t = self.steps(drive, t, rate, 1, gaze=(0.0, 0.0))
                self.assertEqual(drive.steer.state, "Центр")
                self.assertTrue(drive.ready)
                self.assertFalse(drive.moving)
                stopped = drive.tick(self.now).copy()
                self.assertGreater(stopped[0], moved[0])

                t = self.steps(drive, t, rate, frame_count(rate, 0.8))
                np.testing.assert_allclose(drive.tick(self.now), stopped)
                self.assertEqual(drive.steer.state, "Центр")

                # At center the same long blink does produce one click.
                t = self.steps(
                    drive, t, rate,
                    frame_count(rate, BLINK_DURATION) + 2,
                    aperture=CLOSED,
                )
                t = self.steps(drive, t, rate, 1, aperture=OPEN)
                self.assertTrue(drive.take_click(self.now))
                self.assertFalse(drive.take_click(self.now))

    def test_face_loss_cancels_pending_click_and_recovers(self):
        for rate in RATES:
            with self.subTest(rate=rate):
                drive = self.new_drive()
                t = self.steps(drive, self.now, rate, frame_count(rate, 0.6))
                t = self.steps(
                    drive, t, rate,
                    frame_count(rate, BLINK_DURATION) + 2,
                    aperture=CLOSED,
                )
                t = self.steps(drive, t, rate, 1, aperture=OPEN)
                self.assertIsNotNone(drive.pending)

                # Face geometry disappears before the click is taken.
                t = self.steps(
                    drive, t, rate, 1, gaze=None, aperture=OPEN, geometry=None
                )
                self.assertIsNone(drive.pending)
                self.assertFalse(drive.take_click(self.now))
                self.assertEqual(drive.steer.state, "Нет взгляда")
                self.assertFalse(drive.ready)
                frozen = drive.tick(self.now).copy()
                np.testing.assert_allclose(frozen, (0.5, 0.5))

                # Missing aperture and a stale frame also count as face loss.
                t = self.steps(drive, t, rate, 2, aperture=None)
                self.assertEqual(drive.steer.state, "Нет взгляда")
                np.testing.assert_allclose(drive.tick(self.now), frozen)

                stale_t = t + 1 / rate
                self.now = stale_t + directional.MAX_SAMPLE_AGE + 0.05
                drive.consume(self.sample(stale_t, aperture=OPEN))
                self.assertEqual(drive.steer.state, "Нет взгляда")
                self.assertFalse(drive.ready)
                np.testing.assert_allclose(drive.tick(self.now), frozen)

                # Recovery: fresh center samples arm a new long blink.
                t = self.steps(
                    drive, self.now, rate, frame_count(rate, 0.6), aperture=OPEN
                )
                self.assertEqual(drive.steer.state, "Центр")
                self.assertTrue(drive.ready)
                t = self.steps(
                    drive, t, rate,
                    frame_count(rate, BLINK_DURATION) + 2,
                    aperture=CLOSED,
                )
                t = self.steps(drive, t, rate, 1, aperture=OPEN)
                self.assertTrue(drive.take_click(self.now))

    def test_face_loss_during_motion_freezes_until_recovery(self):
        for rate in RATES:
            with self.subTest(rate=rate):
                drive = self.new_drive()
                t = self.steps(drive, self.now, rate, frame_count(rate, 0.6))
                t = self.steps(
                    drive, t, rate, frame_count(rate, 1.0), gaze=(0.25, 0.0)
                )
                self.assertEqual(drive.steer.state, "Движение")
                self.assertTrue(drive.moving)
                moved = drive.tick(self.now).copy()
                self.assertGreater(moved[0], 0.68)

                t = self.steps(
                    drive, t, rate, 1, gaze=None, aperture=OPEN, geometry=None
                )
                self.assertEqual(drive.steer.state, "Нет взгляда")
                self.assertFalse(drive.ready)
                self.assertFalse(drive.moving)
                stopped = drive.tick(self.now).copy()
                self.assertGreaterEqual(stopped[0], moved[0])
                self.assertLessEqual(stopped[0], 1.0)

                t = self.steps(
                    drive, t, rate, 3, gaze=None, aperture=OPEN, geometry=None
                )
                np.testing.assert_allclose(drive.tick(self.now), stopped)

                t = self.steps(drive, t, rate, frame_count(rate, 0.6))
                self.assertEqual(drive.steer.state, "Центр")
                self.assertTrue(drive.ready)
                self.assertFalse(drive.moving)

    def test_downward_narrowed_lids_steer_and_return_stops(self):
        for rate in RATES:
            with self.subTest(rate=rate):
                drive = self.new_drive()
                t = self.steps(drive, self.now, rate, frame_count(rate, 0.6))
                # Downward gaze naturally narrows the lids below the old 0.68 gate.
                t = self.steps(
                    drive, t, rate, frame_count(rate, 1.0),
                    gaze=(0.0, 0.25), aperture=(0.58, 0.58),
                )
                self.assertEqual(drive.steer.state, "Движение")
                moved = drive.tick(self.now).copy()
                self.assertAlmostEqual(moved[0], 0.5)
                self.assertGreater(moved[1], 0.68)
                self.assertLess(moved[1], 1.0)

                t = self.steps(drive, t, rate, 1, aperture=(0.58, 0.58))
                self.assertEqual(drive.steer.state, "Центр")
                self.assertTrue(drive.ready)
                stopped = drive.tick(self.now).copy()
                self.assertGreater(stopped[1], moved[1])
                t = self.steps(drive, t, rate, frame_count(rate, 0.6))
                np.testing.assert_allclose(drive.tick(self.now), stopped)

    def test_upward_narrowed_lids_stay_rejected_asymmetry(self):
        for rate in RATES:
            with self.subTest(rate=rate):
                drive = self.new_drive()
                t = self.steps(drive, self.now, rate, frame_count(rate, 0.6))
                t = self.steps(
                    drive, t, rate, frame_count(rate, 1.0),
                    gaze=(0.0, -0.25), aperture=(0.58, 0.58),
                )
                self.assertEqual(drive.steer.state, "Нет взгляда")
                self.assertFalse(drive.ready)
                np.testing.assert_allclose(drive.tick(self.now), (0.5, 0.5))

    def test_downward_closed_eyes_stop_and_never_click_until_reopen(self):
        for rate in RATES:
            with self.subTest(rate=rate):
                drive = self.new_drive()
                t = self.steps(drive, self.now, rate, frame_count(rate, 0.6))
                t = self.steps(
                    drive, t, rate, frame_count(rate, 0.8),
                    gaze=(0.0, 0.25), aperture=(0.58, 0.58),
                )
                self.assertEqual(drive.steer.state, "Движение")
                moved = drive.tick(self.now).copy()
                self.assertGreater(moved[1], 0.68)

                # Closed lids must still freeze motion and cancel a click.
                t = self.steps(
                    drive, t, rate, frame_count(rate, BLINK_DURATION) + 2,
                    gaze=(0.0, 0.25), aperture=CLOSED,
                )
                self.assertIsNone(drive.pending)
                self.assertFalse(drive.take_click(self.now))
                self.assertEqual(drive.steer.state, "Нет взгляда")
                frozen = drive.tick(self.now).copy()
                self.assertGreaterEqual(frozen[1], moved[1])

                t = self.steps(
                    drive, t, rate, 1, gaze=(0.0, 0.25), aperture=(0.58, 0.58)
                )
                self.assertIsNone(drive.pending)
                self.assertFalse(drive.take_click(self.now))
                t = self.steps(
                    drive, t, rate, 2, gaze=(0.0, 0.25), aperture=(0.58, 0.58)
                )
                self.assertIsNone(drive.pending)
                self.assertFalse(drive.take_click(self.now))
                self.assertEqual(drive.steer.state, "Движение")
                self.assertGreater(drive.tick(self.now)[1], frozen[1])

                # At center a true long blink still gives exactly one click.
                t = self.steps(
                    drive, t, rate, 1, aperture=(0.58, 0.58)
                )
                self.assertEqual(drive.steer.state, "Центр")
                t = self.steps(drive, t, rate, frame_count(rate, 0.6))
                t = self.steps(
                    drive, t, rate, frame_count(rate, BLINK_DURATION) + 2,
                    aperture=CLOSED,
                )
                t = self.steps(drive, t, rate, 1, aperture=OPEN)
                self.assertTrue(drive.take_click(self.now))
                self.assertFalse(drive.take_click(self.now))

    def test_partial_lid_narrowing_after_down_does_not_click_at_center(self):
        for rate in RATES:
            with self.subTest(rate=rate):
                drive = self.new_drive()
                t = self.steps(drive, self.now, rate, frame_count(rate, 0.6))
                t = self.steps(
                    drive, t, rate, frame_count(rate, 0.8),
                    gaze=(0.0, 0.25), aperture=(0.58, 0.58),
                )
                self.assertEqual(drive.steer.state, "Движение")
                # Narrowing between the blink boundary and the down gate is
                # gaze-related, not a completed long blink.
                t = self.steps(
                    drive, t, rate, frame_count(rate, 1.2),
                    gaze=(0.0, 0.25), aperture=(0.42, 0.42),
                )
                self.assertIsNone(drive.pending)
                t = self.steps(drive, t, rate, 1, aperture=OPEN)
                self.assertEqual(drive.steer.state, "Центр")
                self.assertIsNone(drive.pending)
                self.assertFalse(drive.take_click(self.now))

    def test_start_restores_vertical_gains_and_reset_clears_practice_state(self):
        drive = self.new_drive()
        drive.steer.vertical_gains = (1.25, 0.8)
        drive.start((0.5, 0.5))
        self.assertEqual(drive.steer.vertical_gains, (1.25, 0.8))

        practice = SimpleNamespace()
        practice.vertical = object()
        directional.Practice.reset(practice)
        self.assertIsNone(practice.vertical)
        self.assertIsNone(practice.drive)

    def test_practice_vertical_hooks_are_called_in_order(self):
        practice = SimpleNamespace(
            closed=False, screen_px=SCREEN, speed=1.0, duration=0.0,
            model=self.model, drive=None, hits=0, clicks=0, flash=0,
            fix=SimpleNamespace(
                push=lambda t, g, v: np.tile(
                    np.array([0.0, 0.0, 1.0, 1.0]), (7, 1)
                )
            ),
        )
        started = []
        practice.start_vertical = lambda steer: started.append(steer)
        self.now = 100.0
        directional.Practice.consume(practice, self.sample(99.9))
        self.assertIsNotNone(practice.drive)
        self.assertEqual(started, [practice.drive.steer])

        calls = []
        practice.drive.consume = lambda sample: calls.append("consume")
        practice.collect_vertical = lambda sample: True
        directional.Practice.consume(practice, self.sample(99.95))
        self.assertEqual(calls, [])
        practice.collect_vertical = lambda sample: False
        directional.Practice.consume(practice, self.sample(99.96))
        self.assertEqual(calls, ["consume"])

        tick_calls = []
        practice.vertical = object()
        practice.settings = dict(screen=list(SCREEN))
        practice.owner = SimpleNamespace(key=lambda: practice.settings)
        practice.isVisible = lambda: True
        practice.isMinimized = lambda: False
        practice.update = lambda: tick_calls.append("update")
        practice.drive.tick = lambda now: tick_calls.append("drive")
        directional.Practice.tick(practice, self.now)
        self.assertEqual(tick_calls, ["update"])

        key_calls = []
        practice.skip_vertical = lambda: key_calls.append("skip")
        directional.Practice.keyPressEvent(practice, SimpleNamespace(
            isAutoRepeat=lambda: False, key=lambda: Qt.Key.Key_Return
        ))
        self.assertEqual(key_calls, ["skip"])


if __name__ == "__main__":
    unittest.main()
