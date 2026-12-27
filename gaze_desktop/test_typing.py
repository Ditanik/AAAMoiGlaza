"""Verify selection and external-input state without a camera or OS injection."""

import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from .external_input import ExternalInput, Window
from .local_dictionary import LocalDictionary
from .styles import stylesheet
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
        self.assertEqual(self.view.text_edit.toPlainText(), "")
        self.view.observe(target, 0.94, 5.05)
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

    def gesture_stream(self, target, fps, start, duration):
        begin, end = 0.6, 0.6 + duration
        for sample in range(math.ceil((end + 0.35) * fps)):
            offset = sample / fps
            closed = begin <= offset < end
            self.view.observe(None if closed else target, 0.93, start + offset,
                              blink=closed, frame_quality=0.93)

    def test_deliberate_blink_and_natural_blinks_at_multiple_frame_rates(self):
        self.view.set_method("gesture")
        self.application.processEvents()
        target = self.position("char:й")
        for fps in (7.5, 15, 30):
            with self.subTest(fps=fps):
                self.view.text_edit.clear()
                self.view.reset_gaze()
                for index, natural in enumerate((0.10, 0.15, 0.18)):
                    self.gesture_stream(target, fps, 1.0 + index * 2, natural)
                    self.assertEqual(self.view.text_edit.toPlainText(), "")
                self.gesture_stream(target, fps, 7.0, 0.50)
                self.assertEqual(self.view.text_edit.toPlainText(), "й")
                self.gesture_stream(target, fps, 9.0, 0.48)
                self.assertEqual(self.view.text_edit.toPlainText(), "йй")

    def test_one_missing_closed_frame_and_delayed_gaze_recovery_at_low_fps(self):
        self.view.set_method("gesture")
        self.application.processEvents()
        target = self.position("char:й")
        for index in range(14):
            point, quality, closed = target, 0.91, False
            if 8 <= index < 12:
                point, closed = None, True
            if index == 9:
                point, quality, closed = None, 0.0, False
            if index == 12:
                point = None
            self.view.observe(point, quality, 1.0 + index / 7.5, blink=closed, frame_quality=quality)
        self.assertEqual(self.view.text_edit.toPlainText(), "")
        self.view.observe(target, 0.91, 1.0 + 14 / 7.5, frame_quality=0.91)
        self.assertEqual(self.view.text_edit.toPlainText(), "й")

    def test_long_loss_or_gaze_jump_cannot_confirm_pending_key(self):
        self.view.set_method("gesture")
        self.application.processEvents()
        target = self.position("char:й")
        neighbor = self.position("char:ц")
        for start, lost in ((1.0, True), (5.0, False)):
            self.fixate(target, start)
            for offset in range(7):
                self.view.observe(None, 0.92, start + 0.60 + offset * 0.05, blink=True, frame_quality=0.92)
            first = start + (1.3 if lost else 0.95)
            self.view.observe(target, 0.92, first, frame_quality=0.92)
            self.view.observe(target if lost else neighbor, 0.92, first + 0.13, frame_quality=0.92)
            self.assertEqual(self.view.text_edit.toPlainText(), "")

    def test_app_pause_cancels_pending_blink(self):
        self.view.set_method("gesture")
        self.application.processEvents()
        target = self.position("char:й")
        self.fixate(target, 1.0)
        for offset in range(7):
            self.view.observe(None, 0.91, 1.60 + offset * 0.05, blink=True, frame_quality=0.91)
        self.view.emergency_stop()
        self.view.set_paused(False)
        self.view.observe(target, 0.92, 1.95, frame_quality=0.92)
        self.view.observe(target, 0.92, 2.0, frame_quality=0.92)
        self.assertEqual(self.view.text_edit.toPlainText(), "")

    def test_completion_replaces_current_word_and_keeps_following_punctuation(self):
        self.view.text_edit.setPlainText("😀 Прᴀ, друг")
        cursor = self.view.text_edit.textCursor()
        cursor.setPosition(5)
        self.view.text_edit.setTextCursor(cursor)
        self.assertIn("Привет", self.view.suggestions)
        self.assertIn("и", self.view.marked_letters)
        self.view.accept_token(f"word:{self.view.suggestions.index('Привет')}")
        self.assertEqual(self.view.text_edit.toPlainText(), "😀 Привет, друг")
        self.view.accept_token("undo")
        self.assertEqual(self.view.text_edit.toPlainText(), "😀 Прᴀ, друг")
        self.view.text_edit.clear()
        self.view.accept_token("п")
        self.view.accept_token("р")
        self.view.accept_token("word:0")
        self.view.accept_token(",")
        self.assertEqual(self.view.text_edit.toPlainText(), "привет,")
        self.view.accept_token("undo")
        self.assertEqual(self.view.text_edit.toPlainText(), "привет ")
        self.view.text_edit.setPlainText("друг")
        self.view.accept_token("word:0")
        self.assertEqual(self.view.text_edit.toPlainText(), "привет друг")

    def test_word_change_and_camera_loss_cancel_blink_confirmation(self):
        self.view.set_method("gesture")
        self.view.text_edit.setPlainText("пр")
        self.view.text_edit.moveCursor(self.view.text_edit.textCursor().MoveOperation.End)
        self.application.processEvents()
        center = self.view._rect(self.view.suggestion_buttons[0]).center()
        point = center.x(), center.y()
        for start, change_word in ((1.0, True), (5.0, False)):
            self.fixate(point, start)
            for offset in range(7):
                self.view.observe(None, 0.94, start + 0.60 + offset * 0.05, blink=True, frame_quality=0.94)
            if change_word:
                self.view.text_edit.setPlainText("сп")
                self.view.text_edit.moveCursor(self.view.text_edit.textCursor().MoveOperation.End)
            else:
                self.view.camera_lost()
                self.assertIn("камеру", self.view.status.text())
            self.view.observe(point, 0.93, start + 0.95)
            self.view.observe(point, 0.93, start + 1.05)
            self.assertEqual(self.view.text_edit.toPlainText(), "сп")
            self.assertFalse(self.view.camera_missing)

    def test_layout_has_equal_key_widths_and_preserves_languages_in_large_theme(self):
        self.view.setStyleSheet(stylesheet(dark=True, large=True))
        self.view.resize(665, 500)
        for language, first_row in (("ru", "йцукенгшщзхъ"), ("en", "qwertyuiop")):
            if self.view.language != language:
                self.view.accept_token("language")
            self.application.processEvents()
            keys = self.view.keyboard[:len(first_row)]
            self.assertEqual("".join(key.text() for key in keys), first_row)
            widths = [key.width() for key in keys]
            self.assertLessEqual(max(widths) - min(widths), 1)
            self.assertGreater(min(widths), 35)
        self.view.accept_token("case")
        self.assertEqual(self.view.keyboard[0].text(), "Q")
        self.view.accept_token("symbols")
        self.assertEqual(self.view.keyboard[0].text(), "1")

    def test_personal_dictionary_ui_is_explicit_local_and_clearable(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "words.json"
            view = TypingView(dictionary_path=path)
            view.show()
            view.text_edit.setPlainText("тетратест черновик")
            view.text_edit.moveCursor(view.text_edit.textCursor().MoveOperation.End)
            self.assertFalse(path.exists())
            view.accept_token("dictionary")
            self.assertFalse(view.dictionary_add.isEnabled())
            view.accept_token("dictionary:toggle")
            self.assertTrue(path.exists())
            self.assertEqual(LocalDictionary(path).count, 0)
            cursor = view.text_edit.textCursor()
            cursor.setPosition(4)
            view.text_edit.setTextCursor(cursor)
            view.accept_token("dictionary:add")
            persisted = path.read_text(encoding="utf-8")
            self.assertIn("тетратест", persisted)
            self.assertNotIn("черновик", persisted)
            self.assertEqual(view.suggestions[0], "тетратест")
            view.accept_token("dictionary:toggle")
            self.assertNotIn("тетратест", view.suggestions)
            self.assertFalse(LocalDictionary(path).enabled)
            view.accept_token("dictionary:clear")
            self.assertEqual(LocalDictionary(path).count, 0)
            self.assertNotIn("тетратест", path.read_text(encoding="utf-8"))
            view.close()

    def test_dictionary_edits_from_two_instances_preserve_explicit_words(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "words.json"
            first = LocalDictionary(path)
            first.set_enabled(True)
            second = LocalDictionary(path)
            first.add("en", "Grace")
            second.add("ru", "Ёжик")
            self.assertEqual(LocalDictionary(path).suggestions("en"), ("grace",))
            self.assertEqual(LocalDictionary(path).suggestions("ru"), ("ёжик",))
            first.set_enabled(False)
            with self.assertRaises(ValueError):
                second.add("en", "word")
            self.assertEqual(LocalDictionary(path).count, 2)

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
