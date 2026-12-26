import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QRect, QSettings, Qt
from PyQt6.QtWidgets import QApplication

from .app import MainWindow, TargetSurface, fit_window_rect
from .benchmark import edit_distance, typing_metrics
from .vision import Observation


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

    def test_scanning_receives_camera_frames_without_a_profile(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = QSettings(str(Path(directory) / "test.ini"), QSettings.Format.IniFormat)
            with patch("gaze_desktop.app.QSettings", return_value=settings):
                window = MainWindow(camera_enabled=False)
            try:
                window.show()
                self.app.processEvents()
                window.profile = None
                window.navigate("input")
                window.typing.set_method("scan")
                with patch("gaze_desktop.app.QApplication.applicationState", return_value=Qt.ApplicationState.ApplicationActive):
                    with patch.object(window.typing, "observe") as observe:
                        window.handle_frame(Observation(5., None, .8, True, "", eye_closed=(True, True)))
                        observe.assert_called_once_with(None, .8, 5., blink=True, eye_closed=(True, True))
            finally:
                window.close()

    def test_typing_metrics_cyrillic(self):
        self.assertEqual(edit_distance("привет", "пирвет"), 2)
        report = typing_metrics("глаза", "глаз", 12, 1)
        self.assertEqual(report["cer"], .2)
        self.assertEqual(report["corrections"], 1)
        self.assertEqual(report["wpm_5_chars"], 4.0)
