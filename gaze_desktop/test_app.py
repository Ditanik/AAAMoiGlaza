import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QRect, QSettings
from PyQt6.QtWidgets import QApplication

from .app import MainWindow, TargetSurface, fit_window_rect
from .benchmark import CameraCheck, edit_distance, typing_metrics
from .vision import Observation
from .benchmark import PHRASES
from .calibration import Calibration
from .test_models import run


class DesktopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_window_restore_fits_work_area_and_supports_fullscreen(self):
        geometry = QRect(0, 0, 800, 640)
        desired = QRect(1400, -900, 1200, 770)
        self.assertTrue(geometry.contains(fit_window_rect(desired, geometry)))
        with tempfile.TemporaryDirectory() as directory:
            settings = QSettings(str(Path(directory) / "test.ini"), QSettings.Format.IniFormat)
            settings.setValue("windowRect", desired)
            with patch("gaze_desktop.app.QSettings", return_value=settings):
                window = MainWindow(camera_enabled=False)
            try:
                window.show()
                self.app.processEvents()
                self.assertTrue(window.screen.availableGeometry().contains(window.geometry()))
                window.toggle_maximized()
                self.app.processEvents()
                self.assertTrue(window.isMaximized())
                window.toggle_fullscreen()
                self.app.processEvents()
                self.assertTrue(window.isFullScreen())
                window.toggle_fullscreen()
                self.app.processEvents()
                self.assertTrue(window.isMaximized())
                window.navigate("input")
                self.assertIs(window.pages.currentWidget(), window.page_scrolls["input"])
            finally:
                window.close()

    def test_motion_and_settling_precede_labelled_samples(self):
        now = 0.0
        surface = TargetSurface(clock=lambda: now)
        surface.set_target((.1, .2), "")
        self.assertFalse(surface.accepts_samples(now))
        now = 1.0
        self.assertTrue(surface.accepts_samples(now))
        surface.set_target((.8, .7), "")
        self.assertAlmostEqual(surface.visible_target(now)[0], .1)
        middle = surface.visible_target(now + surface.duration / 2)
        self.assertAlmostEqual(middle[0], .45)
        self.assertAlmostEqual(middle[1], .45)
        self.assertFalse(surface.accepts_samples(now + surface.duration + .1))
        self.assertTrue(surface.accepts_samples(now + surface.duration + surface.settling + .01))

    def test_research_checks_work_without_a_profile(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = QSettings(str(Path(directory) / "test.ini"), QSettings.Format.IniFormat)
            with patch("gaze_desktop.app.QSettings", return_value=settings):
                window = MainWindow(camera_enabled=False)
            try:
                window.show()
                self.app.processEvents()
                window.profile = None
                window.navigate("research")
                window.run_synthetic_check()
                self.assertIn("ridge", window.last_synthetic)
                self.assertFalse(window.accuracy_button.isEnabled())
                window.camera_check = CameraCheck(1.)
                for index in range(45):
                    timestamp = 1. + index / 7.5
                    window.camera_check.record(Observation(timestamp, (0.,) * 10, .9, False, "Глаза в кадре",
                                                          capture_fps=7.5, capture_size=(640, 480)), timestamp + .014)
                window.finish_camera_check(7.)
                self.assertEqual(window.last_camera_check["capture_fps_median"], 7.5)
                self.assertIn("7.5", window.camera_check_summary.text())
            finally:
                window.close()

    def test_game_calibration_checks_camera_before_showing_first_target(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = QSettings(str(Path(directory) / "test.ini"), QSettings.Format.IniFormat)
            with patch("gaze_desktop.app.QSettings", return_value=settings):
                window = MainWindow(camera_enabled=False)
            try:
                window.show()
                with patch("gaze_desktop.app.time.monotonic", return_value=10.):
                    window.latest = Observation(10., None, 0., False, "Камера не видит глаза.")
                    window.start_calibration("firefly")
                with patch.object(window, "surface_has_focus", return_value=True):
                    window.poll_surface(10.3)
                    self.assertIsNone(window.surface.target)
                    self.assertIn("не видит глаза", window.surface.camera_line)
                    for stamp in (10.4, 10.55, 10.7):
                        window.latest = Observation(stamp, (.5,) * 10, .9, False, "Глаза в кадре")
                        window.handle_frame(window.latest)
                    window.poll_surface(10.71)
                self.assertEqual(window.surface.target, (.5, .5))
                self.assertEqual(window.run.game, "firefly")
                self.assertEqual(window.run.completed, 0)
                self.assertFalse(window.surface.accepts_samples(window.surface.samples_after - .1))
            finally:
                window.close()

    def test_missing_eyes_keep_preflight_open_with_visible_reason(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = QSettings(str(Path(directory) / "test.ini"), QSettings.Format.IniFormat)
            with patch("gaze_desktop.app.QSettings", return_value=settings):
                window = MainWindow(camera_enabled=False)
            try:
                with patch("gaze_desktop.app.time.monotonic", return_value=10.):
                    window.latest = Observation(10., None, 0., False, "Камера не видит глаза.")
                    window.start_calibration("comet")
                with patch.object(window, "surface_has_focus", return_value=True):
                    window.poll_surface(16.1)
                self.assertIsNotNone(window.surface)
                self.assertIsNone(window.surface.target)
                self.assertIn("нет свежих кадров", window.surface.camera_line)
                self.assertIn("настройкам", window.surface.details)
                self.assertIsNone(window.profile)
            finally:
                window.close()

    def test_games_are_playable_with_mouse_without_profile(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = QSettings(str(Path(directory) / "test.ini"), QSettings.Format.IniFormat)
            with patch("gaze_desktop.app.QSettings", return_value=settings):
                window = MainWindow(camera_enabled=False)
            try:
                window.navigate("training")
                self.assertTrue(window.mouse_training.isChecked())
                with patch.object(window, "show_on_screen"):
                    window.start_exercise("arkanoid")
                self.assertTrue(window.exercise.use_mouse)
                self.assertEqual(window.exercise.mode, "arkanoid")
            finally:
                window.close()

    def test_research_trial_uses_selected_model_and_persists_only_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            settings = QSettings(str(path / "test.ini"), QSettings.Format.IniFormat)
            with patch("gaze_desktop.app.QSettings", return_value=settings), \
                    patch("gaze_desktop.app.QStandardPaths.writableLocation", return_value=directory):
                window = MainWindow(camera_enabled=False)
            try:
                window.show()
                window.profile = run(Calibration(window.size_px)).to_profile(window.camera_key, window.screen.name())
                window.update_profile_controls()
                window.algorithm.setCurrentIndex(window.algorithm.findData("linear"))
                with patch.object(window, "camera_ready", return_value=True):
                    window.research.trial_requested.emit("direct", PHRASES[0], 720)
                self.assertEqual(window.practice_model.model.algorithm, "linear")
                self.assertEqual(window.profile.model.algorithm, "ridge")
                self.assertEqual(window.typing_trial["dwell_ms"], 720)
                window.typing.accept_token("з")
                window.finish_typing_trial()
                self.assertEqual(window.last_typing["letter_action_hit_rate"], 0.)
                self.assertEqual(window.history.records["typing"][-1]["input_sources"], ["manual"])
                contents = (path / "measurements.json").read_text(encoding="utf-8")
                self.assertNotIn("expected_text", contents)
                self.assertNotIn('"з"', contents)
            finally:
                window.close()

    def test_typing_metrics_cyrillic(self):
        self.assertEqual(edit_distance("привет", "пирвет"), 2)
        report = typing_metrics("глаза", "глаз", 12, 1)
        self.assertEqual(report["cer"], .2)
        self.assertEqual(report["corrections"], 1)
        self.assertEqual(report["wpm_5_chars"], 4.0)
