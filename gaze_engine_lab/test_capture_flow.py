"""Synthetic offscreen checks for low-FPS capture, prompts and timeout recovery.

No camera, personal profiles or recorded frames are used. All samples are
created in memory with fixed timestamps.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PyQt6.QtCore import QRectF
from PyQt6.QtGui import QPainter
from PyQt6.QtWidgets import QApplication

from . import __main__ as ui
from . import stage as stage_module
from . import stimulus
from .calibration import Fixation
from .stage import CAL, FLIGHT_SECONDS, RETRY_DELAY, Stage


class LowFpsGateTests(unittest.TestCase):
    def setUp(self):
        self.geometry = np.zeros(10)

    def test_periodic_single_noisy_frame_is_tolerated_at_7_5_fps(self):
        fixation = Fixation(0)
        captured = None
        for index in range(12):
            geometry = self.geometry + (index % 6 == 5)
            captured = fixation.push(0.625 + index / 7.5, geometry, [index, 0])
            if captured is not None:
                break
        self.assertIsNotNone(captured)
        self.assertEqual(len(captured), 7)
        np.testing.assert_array_equal(captured[:, 0], [0, 1, 2, 3, 4, 6, 7])

    def test_two_noisy_frames_in_window_are_still_rejected(self):
        fixation = Fixation(0)
        for index in range(40):
            geometry = self.geometry + (index % 3 == 0)
            self.assertIsNone(fixation.push(0.625 + index / 7.5, geometry, [index, 0]))
        self.assertGreaterEqual(len(fixation.window), 7)

    def test_missing_geometry_restarts_with_clear_hint(self):
        fixation = Fixation(0)
        for index in range(6):
            self.assertIsNone(
                fixation.push(0.625 + index / 7.5, self.geometry, [index, 0])
            )
        self.assertIsNone(fixation.push(1.5, None, [9, 0]))
        self.assertEqual(fixation.window, [])
        self.assertIn("Лицо не видно", fixation.message)


class Recorder:
    RenderHint = QPainter.RenderHint

    def __init__(self, device):
        self.painter = QPainter(device)
        self.texts = []

    def __getattr__(self, name):
        return getattr(self.painter, name)

    def drawText(self, *args):
        self.texts.append(args)
        return self.painter.drawText(*args)


class CaptureFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = patch.object(ui, "HOME", Path(self.tmp.name))
        self.home.start()
        self.addCleanup(self.home.stop)
        with patch.object(Path, "home", return_value=Path(self.tmp.name)):
            self.lab = ui.Lab()
        self.addCleanup(self.lab.close)
        self.lab.timer.stop()
        self.lab.show()
        self.lab.history.add = lambda meta, rows: None
        self.profile = {
            "model": dict(center=[0, 0], weights=[[1, 0], [0, 1]], offset=[0, 0]),
            "calibration_s": 12.0,
        }
        self.lab.profile = self.profile

    def make_stage(self, task, mode, now, style=None):
        if style is not None:
            self.lab.stimulus.setCurrentIndex(style)
        with patch.object(stage_module, "monotonic", return_value=now):
            stage = Stage(self.lab, task, mode, self.profile, True)
            self.lab.stage = stage
            stage.showFullScreen()
            self.app.processEvents()
            stage.repaint()
        return stage

    def sample(self, t, features=None, geometry=None):
        features = np.array([0.3, 0.4]) if features is None else np.asarray(features)
        geometry = np.zeros(10) if geometry is None else np.asarray(geometry)
        return SimpleNamespace(
            t=t,
            features=features,
            seq=1,
            obs=SimpleNamespace(features=tuple(geometry), message=""),
            latency=10.0,
            cpu=20.0,
            ram=100.0,
            fps=7.5,
        )

    def feed(self, stage, t, features=None, geometry=None):
        with patch.object(stage_module, "monotonic", return_value=t + 0.01):
            stage.consume(self.sample(t, features, geometry))

    def paint(self, stage, t):
        with patch.object(stage_module, "monotonic", return_value=t):
            stage.repaint()

    def paint_recorded(self, stage, t, draw_log=None):
        created = []

        class Recording(Recorder):
            RenderHint = QPainter.RenderHint

            def __init__(self, device):
                super().__init__(device)
                created.append(self)

        with ExitStack() as stack:
            stack.enter_context(patch.object(stage_module, "QPainter", Recording))
            stack.enter_context(patch.object(stage_module, "monotonic", return_value=t))
            if draw_log is not None:
                stack.enter_context(
                    patch.object(stimulus, "draw", new=lambda *args: draw_log.append(args))
                )
            stage.repaint()
        texts = created[0].texts if created else []
        for recorder in created:
            if recorder.painter.isActive():
                recorder.painter.end()
        created.clear()
        return texts

    def near_rect(self, texts, needle):
        for args in texts:
            if needle in args[-1] and isinstance(args[0], QRectF):
                return args[0]
        return None

    def test_ball_and_blocks_flight_hints_and_clean_collection(self):
        for style_index, style_kind in ((1, stimulus.TRAIL), (2, stimulus.BLOCKS)):
            with self.subTest(style=style_kind):
                self.lab.engine.setCurrentText(ui.PERSONAL)
                self.lab.profile = self.profile
                t0 = 1000.0
                stage = self.make_stage(CAL, 4, t0, style_index)
                stage.advance()  # second target: previous point is the screen centre
                self.assertEqual(stage.index, 1)

                draw_log = []
                t_flight = 1010.0
                texts = self.paint_recorded(stage, t_flight, draw_log)
                self.assertIsNone(stage.since)
                self.assertEqual(len(draw_log), 1)
                self.assertEqual(draw_log[0][3], style_kind)
                self.assertLess(draw_log[0][6], 1.0)
                flight_rect = self.near_rect(texts, "Следите за шариком")
                self.assertIsNotNone(flight_rect)
                w, h = stage.width(), stage.height()
                self.assertAlmostEqual(flight_rect.center().x(), w / 2, delta=170)
                self.assertAlmostEqual(flight_rect.center().y(), h / 2 + 30, delta=90)

                # A frame delivered during the flight is fresh, but never data.
                self.feed(stage, t_flight + 0.3)
                stage.tick(t_flight + 0.7)
                self.assertNotEqual(stage.message, "Нет свежего кадра")
                self.assertIsNone(stage.since)
                self.assertFalse(stage.groups)
                self.assertFalse(stage.rows)

                t_landed = t_flight + FLIGHT_SECONDS + 0.01
                texts = self.paint_recorded(stage, t_landed, draw_log)
                self.assertEqual(stage.since, t_landed)
                self.assertEqual(len(draw_log), 2)
                self.assertEqual(draw_log[-1][6], 1.0)
                target = stage.targets[stage.index]
                landed_rect = self.near_rect(texts, "Смотрите в центр шарика")
                self.assertIsNotNone(landed_rect)
                self.assertAlmostEqual(
                    landed_rect.top(), target[1] * h + 26, delta=24
                )

                # The scenery is not repainted during settling or collection.
                self.paint_recorded(stage, t_landed + 0.05, draw_log)
                self.assertEqual(len(draw_log), 2)

                # Settling frame is ignored, first collection frame is shown.
                self.feed(stage, t_landed + 0.4)
                self.assertFalse(stage.fix.window)
                self.feed(stage, t_landed + 0.6)
                self.assertEqual(len(stage.fix.window), 1)
                texts = self.paint_recorded(stage, t_landed + 0.61, draw_log)
                self.assertEqual(len(draw_log), 2)
                self.assertIsNotNone(self.near_rect(texts, "Смотрите в центр шарика"))

                # Seven clean frames at about 7.5 FPS are stored unchanged.
                for k in range(1, 7):
                    self.feed(stage, t_landed + 0.6 + k * 0.133)
                self.assertEqual(len(stage.groups), 1)
                self.assertEqual(stage.groups[0].shape, (7, 2))
                np.testing.assert_allclose(stage.groups[0], np.tile([0.3, 0.4], (7, 1)))
                self.assertEqual(stage.index, 2)
                stage.close()

    def test_timeout_recovers_automatically_without_skipping_target(self):
        t0 = 2000.0
        stage = self.make_stage(CAL, 1, t0)
        self.assertFalse(stage.personal)
        self.assertEqual(stage.since, t0)
        prior = np.ones((7, 2))
        stage.groups.append(prior)
        stage.advance()
        self.assertEqual(stage.index, 1)
        t1 = 2010.0
        self.paint(stage, t1)
        self.assertEqual(stage.since, t1)

        timeout = t1 + 10.5
        stage.tick(timeout)
        self.assertTrue(stage.retry)
        self.assertEqual(stage.retry_since, timeout)
        self.assertIn("Повторим", stage.retry_reason)
        self.assertEqual(stage.index, 1)
        self.assertEqual(len(stage.groups), 1)

        # The automatic delay keeps the pause, then restores the same target.
        stage.tick(timeout + RETRY_DELAY * 0.5)
        self.assertTrue(stage.retry)
        self.feed(stage, timeout + 0.1)
        self.assertEqual(len(stage.groups), 1)
        self.assertEqual(stage.rows, [])
        stage.tick(timeout + RETRY_DELAY + 0.01)
        self.assertFalse(stage.retry)
        self.assertIsNone(stage.since)
        self.assertEqual(stage.index, 1)
        self.assertEqual(len(stage.groups), 1)
        np.testing.assert_array_equal(stage.groups[0], prior)
        self.assertIn("Повторим", stage.message)

        t2 = timeout + RETRY_DELAY + 1.0
        self.paint(stage, t2)
        self.assertEqual(stage.since, t2)
        for k in range(7):
            self.feed(stage, t2 + 0.6 + k * 0.13)
        self.assertEqual(len(stage.groups), 2)
        self.assertEqual(stage.index, 2)
        np.testing.assert_allclose(stage.groups[-1], np.tile([0.3, 0.4], (7, 1)))
        stage.close()

    def test_long_route_accepts_a_new_position_within_a_round(self):
        self.lab.engine.setCurrentText(ui.PERSONAL)
        self.lab.mode.setCurrentText(ui.seating.ROUTE)
        stage = self.make_stage(CAL, 5, 1000., 0)
        pose = np.zeros(10)
        pose[7:10] = [.5, .5, .24]
        for i in range(3):
            now = 1000. + 2 * i
            self.paint(stage, now)
            # Each fixation is stable, but the centre of the face shifts
            # beyond the former threshold for returning to this round's pose.
            pose[7] = .5 + i * .025
            for frame in range(7):
                self.feed(stage, now + .6 + frame * .13, pose, pose)
            self.assertEqual(stage.index, i + 1)
        self.assertEqual(len(stage.groups), 3)
        stage.close()

    def test_personal_routes_keep_progress_during_temporary_signal_loss(self):
        self.lab.engine.setCurrentText(ui.PERSONAL)
        for mode, count in ((4, 19), (5, 63)):
            with self.subTest(targets=count):
                self.lab.mode.setCurrentIndex(mode)
                stage = self.make_stage(CAL, mode, 1000., 0)
                self.assertEqual(len(stage.targets), count)
                for frame in range(7):
                    self.feed(stage, 1000.6 + frame * .13)
                self.assertEqual(stage.index, 1)
                self.paint(stage, 1002.)
                self.feed(stage, 1002.6, features=[float("nan"), .4])
                self.assertFalse(stage.fix.window)
                stage.tick(1013.)
                self.assertTrue(stage.retry)
                stage.tick(1013. + RETRY_DELAY + .1)
                self.assertFalse(stage.retry)
                self.paint(stage, 1015.)
                for frame in range(7):
                    self.feed(stage, 1015.6 + frame * .13)
                self.assertEqual(stage.index, 2)
                self.assertEqual(len(stage.groups), 2)
                stage.close()


    def test_repeated_loss_stops_instead_of_looping_forever(self):
        stage = self.make_stage(CAL,1,1000.)
        for i in range(3):
            now = 1000.+i*15
            self.paint(stage,now)
            stage.tick(now+11)
            stage.tick(now+14)
        self.assertTrue(stage.retry)
        self.assertIsNone(stage.retry_since)
        self.assertEqual(stage.index,0)
        self.assertFalse(stage.groups)
        stage.close()


if __name__ == "__main__":
    unittest.main()
