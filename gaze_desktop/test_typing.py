"""Verify selection and external-input state without a camera or OS injection."""

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from .external_input import ExternalInput, Window
from .typing_ui import TypingView


class TypingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.view = TypingView()
        self.view.resize(850, 530)
        self.view.show()
        self.view.activateWindow()
        self.application.processEvents()
        self.view.set_options(dwell_ms=400)

    def tearDown(self):
        self.view.close()

    def position(self, token):
        button = next(key for key in self.view.keyboard if key.token == token)
        center = self.view._rect(button).center()
        return center.x(), center.y()

    def fixate(self, target, start, frames=12):
        for offset in range(frames):
            self.view.observe(target, 0.94, start + 0.05 * offset)

    def test_dwell_uses_new_frames_and_requires_looking_away(self):
        target = self.position("char:й")
        for _ in range(50):
            self.view.observe(target, 0.94, 1.0)
        self.assertEqual(self.view.text_edit.toPlainText(), "")
        self.view.observe(target, 0.94, 3.0)
        self.assertEqual(self.view.text_edit.toPlainText(), "")
        self.fixate(target, 3.05)
        self.fixate(target, 4)
        self.assertEqual(self.view.text_edit.toPlainText(), "й")
        self.view.observe(None, 0.0, 5)
        self.fixate(target, 6)
        self.assertEqual(self.view.text_edit.toPlainText(), "й")
        self.fixate((-100, -100), 7, frames=5)
        self.fixate(target, 7.3)
        self.assertEqual(self.view.text_edit.toPlainText(), "йй")

    def test_group_release_guard_survives_layout_change(self):
        self.view.set_method("grouped")
        self.application.processEvents()
        group = self.position("group:йцуке")
        self.fixate(group, 1)
        self.application.processEvents()
        self.assertEqual(self.view.group, "йцуке")
        self.fixate(group, 2)
        self.assertEqual(self.view.text_edit.toPlainText(), "")
        self.fixate((-100, -100), 3, frames=5)
        char = self.position("char:й")
        self.fixate(char, 3.3)
        self.assertEqual(self.view.text_edit.toPlainText(), "й")
        self.assertIsNone(self.view.group)

    def test_short_blink_does_not_confirm_long_blink_can_confirm(self):
        self.view.set_method("gesture")
        self.application.processEvents()
        target = self.position("char:й")
        self.fixate(target, 1)
        self.view.observe(None, 0.9, 1.6, blink=True)
        self.view.observe(None, 0.9, 1.65, blink=True)
        self.view.observe(target, 0.94, 1.7)
        self.assertEqual(self.view.text_edit.toPlainText(), "")
        self.fixate(target, 2)
        for offset in range(7):
            self.view.observe(None, 0.4, 2.6 + 0.05 * offset, eye_closed=(True, False))
        self.view.observe(None, 0.0, 2.95)
        self.view.observe(target, 0.94, 3.0)
        self.assertEqual(self.view.text_edit.toPlainText(), "")
        self.fixate(target, 4)
        for offset in range(7):
            self.view.observe(None, 0.9, 4.6 + 0.05 * offset, eye_closed=(True, False))
        self.view.observe(None, 0.0, 4.95)
        self.view.observe(target, 0.94, 5.0)
        self.assertEqual(self.view.text_edit.toPlainText(), "й")

    def test_word_suggestion_undo_and_emergency_pause(self):
        self.view.accept_token("п")
        self.view.accept_token("р")
        self.assertEqual(self.view.suggestions[0], "привет")
        self.view.accept_token("word:0")
        self.assertEqual(self.view.text_edit.toPlainText(), "привет ")
        self.view.accept_token("undo")
        self.assertEqual(self.view.text_edit.toPlainText(), "пр")
        self.assertEqual(self.view.stats.corrections, 1)
        self.view.emergency_stop()
        self.view.accept_token("а")
        self.assertEqual(self.view.text_edit.toPlainText(), "пр")

    def scan_frames(self, start, frames, *, closed=False, quality=0.93):
        for offset in range(frames):
            self.view.observe(None, quality, start + 0.05 * offset, eye_closed=(closed, False))

    def test_scanning_freezes_at_blink_and_can_enter_a_letter_without_coordinates(self):
        self.view.set_method("scan")
        self.application.processEvents()
        selected = []
        self.view.selection_committed.connect(lambda action, source: selected.append((action, source)))
        self.scan_frames(1.0, 23)
        self.assertEqual(self.view.scan_key.token, "group:йцуке")
        self.scan_frames(2.15, 7, closed=True)
        self.assertEqual(self.view.scan_key.token, "group:йцуке")
        self.scan_frames(2.50, 1)
        self.application.processEvents()
        self.assertEqual(self.view.group, "йцуке")
        self.assertIsNone(self.view.scan_key)
        self.scan_frames(2.55, 2)
        self.scan_frames(2.65, 7, closed=True)
        self.scan_frames(3.0, 1)
        self.assertEqual(self.view.text_edit.toPlainText(), "")
        self.scan_frames(3.05, 32)
        self.assertEqual(self.view.scan_key.token, "char:ц")
        self.scan_frames(4.65, 7, closed=True)
        self.scan_frames(5.0, 1)
        self.assertEqual(self.view.text_edit.toPlainText(), "ц")
        self.assertEqual(selected, [("ц", "scan")])

    def test_scanning_ignores_short_blinks_and_loses_pending_selection_on_dropouts_or_pause(self):
        self.view.set_method("scan")
        self.application.processEvents()
        self.scan_frames(1.0, 11)
        self.assertEqual(self.view.scan_key.token, "group:йцуке")
        self.scan_frames(1.55, 2, closed=True)
        self.scan_frames(1.65, 1)
        self.assertIsNone(self.view.group)
        self.scan_frames(1.70, 10)
        self.scan_frames(2.20, 6, closed=True)
        self.scan_frames(2.50, 1, quality=0)
        self.scan_frames(2.55, 7)
        self.assertIsNone(self.view.group)
        self.view.emergency_stop()
        self.scan_frames(3.0, 15)
        self.scan_frames(3.75, 7, closed=True)
        self.scan_frames(4.10, 1)
        self.assertIsNone(self.view.group)
        self.assertIsNone(self.view.scan_key)
        self.assertTrue(self.view.paused)

    def test_scanning_excludes_destructive_and_external_keys(self):
        self.view.set_method("scan")
        self.application.processEvents()
        options = [key.token for key in self.view._scan_targets()]
        self.assertTrue(set(("pause", "char: ", "backspace", "undo")).issubset(options))
        self.assertFalse(set(("pin", "send", "clear")).intersection(options))


class _Backend:
    def __init__(self):
        self.current = Window(1, os.getpid() + 1, "Цель")
        self.escape = False
        self.deliveries = []

    def foreground(self):
        return self.current

    def escape_pressed(self):
        return self.escape

    def send(self, value, target):
        if not target.matches(self.current):
            raise RuntimeError("Чужое окно")
        self.deliveries.append((value, target))


class ExternalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def test_one_shot_pinned_window_and_escape(self):
        backend = _Backend()
        service = ExternalInput(backend)
        with patch("gaze_desktop.external_input.time.monotonic") as clock:
            clock.return_value = 10
            service.pin()
            clock.return_value = 16
            service._tick()
            target = service.target
            self.assertEqual(target, backend.current)
            service.send("проверка")
            backend.escape = True
            clock.return_value = 17
            service._tick()
            self.assertIsNone(service.target)
            self.assertEqual(service.pending_text, "")
            self.assertEqual(backend.deliveries, [])
            backend.escape = False
            service.pin()
            clock.return_value = 23
            service._tick()
            service.send("проверка")
            clock.return_value = 28
            service._tick()
            service._tick()
        self.assertEqual(backend.deliveries, [("проверка", target)])
        self.assertIsNone(service.target)

    def test_changed_window_and_multiline_do_not_receive_text(self):
        backend = _Backend()
        service = ExternalInput(backend)
        with patch("gaze_desktop.external_input.time.monotonic") as clock:
            clock.return_value = 10
            service.pin()
            clock.return_value = 16
            service._tick()
            service.send("первая\nвторая")
            self.assertFalse(service.phase)
            self.assertFalse(service.pending_text)
            service.send("одна строка")
            backend.current = Window(backend.current.handle, backend.current.process, "Другая вкладка")
            clock.return_value = 21
            service._tick()
        self.assertEqual(backend.deliveries, [])
        self.assertIsNone(service.target)


if __name__ == "__main__":
    unittest.main()
