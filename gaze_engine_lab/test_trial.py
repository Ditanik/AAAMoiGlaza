import unittest
from unittest.mock import patch

from . import pointer


class FakeBackend:
    def __init__(self, position=(500, 300)):
        self.position_xy = position
        self.moves = []
        self.clicks = 0
        self.key = None
        self.down = False

    def position(self):
        return self.position_xy

    def move(self, x, y):
        self.moves.append((x, y))
        self.position_xy = (x, y)

    def click(self):
        self.clicks += 1

    def stop_key(self, *, recent):
        return self.key

    def mouse_down(self):
        return self.down


class FakeDrive:
    def __init__(self):
        self.last_valid = 0.0
        self.status = "Центр"
        self.moving = True
        self.point = (0.52, 0.5)
        self.pending = False
        self.started = None
        self.ticks = 0

    def start(self, position):
        self.started = position

    def tick(self, now):
        self.ticks += 1
        self.status = "Движение" if self.moving else "Центр"
        return self.point

    def take_click(self, now):
        click, self.pending = self.pending, False
        return click


class TrialPointerTests(unittest.TestCase):
    def setUp(self):
        self.now = 10.0
        self.backend = FakeBackend()
        self.drive = FakeDrive()
        self.pointer = pointer.Pointer(
            (0, 0, 1000, 600), backend=self.backend, drive=self.drive
        )
        self.clock = patch.object(pointer, "monotonic", lambda: self.now)
        self.clock.start()
        self.addCleanup(self.clock.stop)

    def start(self):
        self.assertTrue(self.pointer.start())
        self.drive.last_valid = self.now
        self.assertAlmostEqual(self.drive.started[0], 500 / 999)
        self.assertAlmostEqual(self.drive.started[1], 300 / 599)
        self.pointer._armed = True

    def test_trial_requires_neutral_after_confirmation(self):
        self.assertTrue(self.pointer.start())
        self.frame(moving=True,click=True)
        self.assertFalse(self.pointer._armed)
        self.frame(moving=False)
        self.frame(.51,moving=False,click=True)
        self.assertTrue(self.pointer._armed)
        self.assertFalse(self.backend.moves or self.backend.clicks)

    def frame(self, dt=0.1, *, moving=None, click=False, valid=True):
        self.now += dt
        if valid:
            self.drive.last_valid = self.now
        if moving is not None:
            self.drive.moving = moving
        if click:
            self.drive.pending = True
        self.pointer.tick(self.now)

    def test_stopping_direction_halts_movement_and_stop_is_final(self):
        self.start()
        self.frame(moving=True)
        self.assertEqual(self.backend.moves, [(519, 300)])
        self.assertTrue(self.pointer.active)

        self.frame(moving=False)
        self.assertEqual(self.backend.moves, [(519, 300)])
        self.assertTrue(self.pointer.active)
        self.assertIn("По направлению", self.pointer.reason)

        ticks = self.drive.ticks
        self.pointer.stop("Стоп")
        self.frame(moving=True)
        self.assertFalse(self.pointer.active)
        self.assertEqual(self.drive.ticks, ticks)
        self.assertEqual(self.backend.moves, [(519, 300)])
        self.assertEqual(self.backend.clicks, 0)

    def test_trial_times_out_before_clicks_or_movement(self):
        self.start()
        self.frame(59.9, moving=False)
        self.assertTrue(self.pointer.active)

        self.frame(0.1, moving=False, click=True)
        self.assertFalse(self.pointer.active)
        self.assertEqual(self.pointer.reason, "Проба завершена")
        self.assertEqual(self.backend.clicks, 0)
        self.assertEqual(self.backend.moves, [])
        self.assertEqual(self.drive.ticks, 1)

        self.frame(0.1, moving=False, click=True)
        self.assertEqual(self.backend.clicks, 0)
        self.assertEqual(self.drive.ticks, 1)

    def test_manual_interception_cancels_pending_click(self):
        cases = (
            ("mouse", lambda b: setattr(b, "down", True), "Ручное управление"),
            ("esc", lambda b: setattr(b, "key", "Esc"), "Esc"),
            ("f8", lambda b: setattr(b, "key", "F8"), "F8"),
            (
                "cursor_moved",
                lambda b: setattr(b, "position_xy", (501, 300)),
                "мышью",
            ),
        )
        for name, intervene, reason in cases:
            with self.subTest(name=name):
                self.now = 10.0
                self.backend = FakeBackend()
                self.drive = FakeDrive()
                self.pointer = pointer.Pointer(
                    (0, 0, 1000, 600), backend=self.backend, drive=self.drive
                )
                self.start()
                self.now += 0.1
                self.drive.last_valid = self.now
                self.drive.pending = True
                intervene(self.backend)
                self.pointer.tick(self.now)
                self.assertFalse(self.pointer.active)
                self.assertIn(reason, self.pointer.reason)
                self.assertEqual(self.backend.clicks, 0)
                self.assertEqual(self.backend.moves, [])
                self.assertEqual(self.drive.ticks, 0)
                self.assertTrue(self.drive.pending)

    def test_click_is_sent_once_and_does_not_move_on_click_tick(self):
        self.start()
        self.drive.point = (.5,.5)
        self.frame(moving=False, click=True)
        self.assertEqual(self.backend.clicks, 1)
        self.assertEqual(self.backend.moves, [])
        self.assertTrue(self.pointer.active)

        self.drive.point = (.52,.5)
        self.frame(moving=True)
        self.assertEqual(self.backend.clicks, 1)
        self.assertEqual(self.backend.moves, [(519, 300)])
        self.assertTrue(self.pointer.active)

    def test_lag_or_late_interception_cancels_click(self):
        self.start()
        self.frame(moving=False,click=True)
        self.assertFalse(self.pointer.active or self.backend.clicks)
        self.start()
        self.drive.point = (.5,.5)
        with patch.object(self.backend,"mouse_down",side_effect=[False,True]):
            self.frame(moving=False,click=True)
        self.assertFalse(self.pointer.active or self.backend.clicks)

    def test_lost_gaze_stops_trial_without_click(self):
        self.start()
        self.now = self.drive.last_valid + 1.49
        self.drive.moving = False
        self.pointer.tick(self.now)
        self.assertTrue(self.pointer.active)
        self.assertEqual(self.drive.ticks, 1)

        self.drive.pending = True
        self.now = self.drive.last_valid + 1.5
        self.pointer.tick(self.now)
        self.assertFalse(self.pointer.active)
        self.assertEqual(self.pointer.reason, "Взгляд потерян")
        self.assertEqual(self.backend.clicks, 0)
        self.assertEqual(self.backend.moves, [])
        self.assertEqual(self.drive.ticks, 1)
        self.assertTrue(self.drive.pending)

        self.pointer.tick(self.now + 0.1)
        self.assertEqual(self.backend.clicks, 0)


if __name__ == "__main__":
    unittest.main()
