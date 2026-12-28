import unittest
from math import hypot
from unittest.mock import Mock, patch

from . import pointer


class PointerTests(unittest.TestCase):
    def setUp(self):
        self.now = 10.0
        self.position = (-500, 300)
        self.backend = Mock(spec=["position", "move", "stop_key", "mouse_down"])
        self.backend.position.side_effect = lambda: self.position
        self.backend.move.side_effect = self.move
        self.backend.stop_key.return_value = None
        self.backend.mouse_down.return_value = False
        self.pointer = pointer.Pointer((-1000, 100, 1000, 600), backend=self.backend)
        self.clock = patch.object(pointer, "monotonic", lambda: self.now)
        self.clock.start()
        self.addCleanup(self.clock.stop)

    def move(self, x, y):
        self.position = x, y

    def frame(self, xy, dt=0.05):
        self.now += dt
        self.pointer.update(self.now, xy)

    def test_explicit_start_and_stop(self):
        self.frame((1, 0))
        self.pointer.tick(self.now)
        self.backend.position.assert_not_called()
        self.backend.move.assert_not_called()
        self.assertFalse(self.pointer.active)
        self.assertTrue(self.pointer.start())
        self.pointer.tick(self.now)
        self.backend.move.assert_not_called()
        self.frame((1, 0))
        self.pointer.tick(self.now)
        self.backend.move.assert_called_once()
        self.pointer.stop()
        self.frame((1, 0))
        self.pointer.tick(self.now)
        self.backend.move.assert_called_once()
        self.assertFalse(self.pointer.active)

    def test_physical_mapping_at_negative_screen_origin_and_bounded_steps(self):
        self.position = (-9, 110)
        self.assertTrue(self.pointer.start())
        self.frame((1, 0))
        self.pointer.tick(self.now)
        self.backend.move.assert_called_once_with(-1, 100)

        self.frame((0, 1))
        self.pointer.tick(self.now)
        x, y = self.position
        self.assertLess(x, -1)
        self.assertGreater(y, 100)
        self.assertLessEqual(hypot(x + 1, y - 100), 32)
        self.assertGreaterEqual(x, -1000)
        self.assertLess(y, 700)
        self.pointer.tick(self.now + 0.01)
        self.assertEqual(self.backend.move.call_count, 2)

    def test_dead_zone_avoids_jitter(self):
        self.assertTrue(self.pointer.start())
        self.frame((0.503, 0.332))
        self.pointer.tick(self.now)
        self.backend.move.assert_not_called()

    def test_bad_predictions_are_discarded_immediately(self):
        for prediction in (None, (float("nan"), 0.5), (1.01, 0.5), (0.5,), (0.5, -0.01)):
            with self.subTest(prediction=prediction):
                self.assertTrue(self.pointer.start())
                self.frame((1, 1))
                self.frame(prediction)
                self.pointer.tick(self.now)
                self.backend.move.assert_not_called()
                self.assertTrue(self.pointer.active)
                self.pointer.stop()

    def test_stale_stream_freezes_recovers_then_times_out(self):
        self.assertTrue(self.pointer.start())
        self.frame((1, 0))
        self.pointer.tick(self.now)
        self.backend.move.assert_called_once()
        self.now += 0.4
        self.pointer.tick(self.now)
        self.backend.move.assert_called_once()
        self.assertTrue(self.pointer.active)
        self.frame((1, 0))
        self.pointer.tick(self.now)
        self.assertEqual(self.backend.move.call_count, 2)
        for _ in range(4):
            self.frame(None, dt=0.4)
            self.pointer.tick(self.now)
        self.assertFalse(self.pointer.active)
        self.assertIn("потерян", self.pointer.reason)
        self.assertEqual(self.backend.move.call_count, 2)

    def test_late_frame_cannot_revive_session_after_timeout(self):
        self.assertTrue(self.pointer.start())
        self.frame((1, 0), dt=2)
        self.pointer.tick(self.now)
        self.backend.move.assert_not_called()
        self.assertFalse(self.pointer.active)

    def test_future_and_out_of_order_frames_are_ignored(self):
        self.assertTrue(self.pointer.start())
        self.pointer.update(self.now + 100, (0, 0))
        self.frame((1, 0))
        self.pointer.update(self.now - 0.01, (0, 0))
        self.pointer.tick(self.now)
        self.assertGreater(self.position[0], -500)

    def test_emergency_keys_work_without_frames(self):
        for key in ("F8", "Esc"):
            with self.subTest(key=key):
                self.backend.stop_key.return_value = None
                self.assertTrue(self.pointer.start())
                self.backend.stop_key.return_value = key
                self.pointer.tick(self.now)
                self.backend.stop_key.assert_called_with(recent=True)
                self.assertFalse(self.pointer.active)
                self.assertIn(key, self.pointer.reason)
        self.backend.move.assert_not_called()

    def test_external_mouse_movement_overrides_gaze_until_explicit_restart(self):
        self.assertTrue(self.pointer.start())
        self.frame((1, 0))
        self.pointer.tick(self.now)
        self.position = self.position[0] + 1, self.position[1]
        self.frame((1, 0))
        self.pointer.tick(self.now)
        self.assertFalse(self.pointer.active)
        self.assertIn("мышью", self.pointer.reason)
        self.frame((1, 0))
        self.pointer.tick(self.now)
        self.backend.move.assert_called_once()

    def test_held_mouse_buttons_prevent_activation_and_drag(self):
        self.backend.mouse_down.return_value = True
        self.assertFalse(self.pointer.start())
        self.backend.mouse_down.return_value = False
        self.assertTrue(self.pointer.start())
        self.frame((1, 0))
        self.backend.mouse_down.return_value = True
        self.pointer.tick(self.now)
        self.assertFalse(self.pointer.active)
        self.backend.move.assert_not_called()

    def test_start_rejects_cursor_on_another_screen(self):
        self.position = (0, 300)
        self.assertFalse(self.pointer.start())
        self.assertIn("за пределами", self.pointer.reason)
        self.backend.move.assert_not_called()

    def test_backend_failure_stops_movement(self):
        self.assertTrue(self.pointer.start())
        self.frame((1, 0))
        self.backend.move.side_effect = OSError("denied")
        self.pointer.tick(self.now)
        self.assertFalse(self.pointer.active)
        self.assertIn("Windows", self.pointer.reason)
        self.pointer.tick(self.now)
        self.backend.move.assert_called_once()


class WindowsPointerTests(unittest.TestCase):
    def test_uses_physical_pixels_and_global_key_states(self):
        user32 = Mock()
        key_states = {0x1B: 0, 0x77: -32768}
        user32.GetAsyncKeyState.side_effect = lambda key: key_states.get(key, 0)

        def get_coordinates(point):
            point._obj.x, point._obj.y = -100, 200
            return True

        user32.GetPhysicalCursorPos.side_effect = get_coordinates
        with (
            patch.object(pointer.sys, "platform", "win32"),
            patch.object(pointer.ctypes, "WinDLL", return_value=user32, create=True),
        ):
            backend = pointer._WindowsPointer()
        self.assertEqual(backend.position(), (-100, 200))
        backend.move(-101, 201)
        user32.SetPhysicalCursorPos.assert_called_once_with(-101, 201)
        self.assertEqual(backend.stop_key(recent=False), "F8")
        key_states.update({0x1B: 1, 0x77: 0, 0x02: -32768})
        self.assertIsNone(backend.stop_key(recent=False))
        self.assertEqual(backend.stop_key(recent=True), "Esc")
        self.assertTrue(backend.mouse_down())


if __name__ == "__main__":
    unittest.main()
