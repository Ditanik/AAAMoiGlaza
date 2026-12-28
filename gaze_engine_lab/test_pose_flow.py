"""Offscreen UI tests for pose-wait flow and zoom failure accounting."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PyQt6.QtGui import QPainter
from PyQt6.QtWidgets import QApplication

from . import __main__ as ui
from . import stage as stage_module
from .calibration import Fixation
from .evidence import zoom_reports
from .head import CUES, HEAD_TEST, TARGETS, TEST_POINT, verify
from .precision import ZOOM_POINTS, ZOOM_TASK
from .stage import CAL, Stage


class PoseFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.mock = patch.object(ui, "HOME", Path(self.tmp.name))
        self.mock.start()
        self.addCleanup(self.mock.stop)
        with patch.object(ui.QMessageBox, "information") as dialog:
            self.lab = ui.Lab()
            self.dialog = dialog
        self.addCleanup(self.lab.close)
        self.lab.timer.stop()
        self.lab.show()
        self.saved = []
        self.lab.history.add = lambda meta, rows: self.saved.append((meta, rows))
        self.profile = {
            "model": dict(center=[0, 0], weights=[[1, 0], [0, 1]], offset=[0, 0]),
            "calibration_s": 12.0,
        }
        self.lab.profile = self.profile

    def vector(self, pose):
        yaw, pitch, roll = pose
        return np.array([0.3, 0.4, 0.1, 0.2, yaw, pitch, roll, 0.5, 0.5, 0.24], float)

    def sample(self, t, pose, full=False):
        vector = self.vector(pose)
        features = vector if full else np.array([0.3, 0.4])
        return SimpleNamespace(
            t=t,
            features=features,
            seq=1,
            obs=SimpleNamespace(features=tuple(vector), message=""),
            latency=10.0,
            cpu=20.0,
            ram=100.0,
            fps=8.0,
        )

    def feed(self, stage, t, pose, full=False):
        with patch.object(stage_module, "monotonic", return_value=t + 0.01):
            stage.consume(self.sample(t, pose, full))

    def paint(self, stage, t):
        with patch.object(stage_module, "monotonic", return_value=t):
            stage.repaint()

    def begin(self, stage, t):
        stage.reset()
        stage.painted = []
        self.paint(stage, t)
        self.assertEqual(stage.since, t)
        self.assertIsInstance(stage.fix, Fixation)

    def stage(self, task, mode=0):
        self.lab.stage = stage = Stage(self.lab, task, mode, self.profile, True)
        stage.showFullScreen()
        self.app.processEvents()
        stage.repaint()
        return stage

    def head_stage(self, aligning=False):
        stage = self.stage(HEAD_TEST)
        stage.aligning = aligning
        return stage

    def neutral_trial(self, stage, t):
        self.begin(stage, t)
        for j in range(5):
            self.feed(stage, t + stage.grace + 0.05 + j * 0.1, (0, 0, 0))
        self.assertEqual(len(stage.rows), 5)
        self.assertEqual(len(stage.neutral_angles), 5)
        np.testing.assert_allclose(stage.neutral_angles, np.zeros((5, 2)))
        stage.tick(t + stage.duration + 0.3)
        self.assertEqual(stage.index, 1)
        self.assertTrue(stage.wait_turn)
        self.assertIsNone(stage.since)

    def confirmed_trial(self, stage, t, pose):
        self.begin(stage, t)
        self.feed(stage, t + 0.10, pose)
        self.assertTrue(stage.wait_turn)
        self.feed(stage, t + 0.44, pose)
        self.assertFalse(stage.wait_turn)
        self.assertIsNone(stage.since)
        measured = t + 1.0
        self.paint(stage, measured)
        before = len(stage.rows)
        for j in range(5):
            self.feed(stage, measured + stage.grace + 0.05 + j * 0.1, pose)
        self.assertEqual(len(stage.rows), before + 5)

    def test_pose_confirmation_waits_before_measurement(self):
        stage = self.head_stage()
        t0 = 1000.0
        self.neutral_trial(stage, t0)
        t1 = 1200.0
        self.begin(stage, t1)
        left = (np.radians(6.0), 0.0, 0.0)
        self.feed(stage, t1 + 0.10, left)
        self.assertTrue(stage.wait_turn)
        self.assertEqual(stage.pose_since, t1 + 0.10)
        self.assertEqual(len(stage.rows), 5)
        self.assertIn("удерживайте", stage.turn_tip)
        self.feed(stage, t1 + 0.35, left)
        self.assertTrue(stage.wait_turn)
        self.assertEqual(len(stage.rows), 5)
        self.feed(stage, t1 + 0.44, left)
        self.assertFalse(stage.wait_turn)
        self.assertIsNone(stage.since)
        self.assertEqual(len(stage.rows), 5)
        measured = t1 + 1.0
        self.paint(stage, measured)
        self.assertEqual(stage.since, measured)
        self.feed(stage, measured + stage.grace + 0.05, left)
        self.assertEqual(len(stage.rows), 6)
        self.assertEqual(stage.rows[-1]["trial"], 1)
        np.testing.assert_allclose(stage.rows[-1]["pose"][0], np.radians(6.0))

    def test_wrong_side_never_confirms(self):
        stage = self.head_stage()
        t0 = 2000.0
        self.neutral_trial(stage, t0)
        left = (np.radians(6.0), 0.0, 0.0)
        self.confirmed_trial(stage, 2200.0, left)
        stage.tick(2200.0 + 1.0 + stage.duration + 0.3)
        self.assertEqual(stage.index, 2)
        self.assertTrue(stage.wait_turn)
        self.assertIsNone(stage.since)
        t2 = 2400.0
        self.begin(stage, t2)
        self.feed(stage, t2 + 0.10, left)
        self.feed(stage, t2 + 0.50, left)
        self.assertTrue(stage.wait_turn)
        self.assertIsNone(stage.pose_since)
        self.assertIn("поверните в другую сторону", stage.turn_tip)
        self.assertFalse(any(r["trial"] == 2 for r in stage.rows))
        right = (-np.radians(6.0), 0.0, 0.0)
        self.feed(stage, t2 + 0.60, right)
        self.assertIn("удерживайте", stage.turn_tip)
        self.feed(stage, t2 + 0.94, right)
        self.assertFalse(stage.wait_turn)
        self.assertIsNone(stage.since)
        self.assertFalse(any(r["trial"] == 2 for r in stage.rows))

    def test_visible_cue_is_painted_while_waiting(self):
        stage = self.head_stage()
        t0 = 3000.0
        self.neutral_trial(stage, t0)
        t1 = 3200.0
        self.begin(stage, t1)
        self.feed(stage, t1 + 0.10, (np.radians(6.0), 0.0, 0.0))
        self.assertTrue(stage.wait_turn)
        drawn = []

        class Recorder:
            RenderHint = QPainter.RenderHint

            def __init__(self, device):
                self.painter = QPainter(device)

            def __getattr__(self, name):
                return getattr(self.painter, name)

            def drawText(self, *args):
                drawn.append(args[-1])
                return self.painter.drawText(*args)

        with patch.object(stage_module, "QPainter", Recorder):
            self.paint(stage, t1 + 0.20)
        self.assertIn(CUES[1], drawn)
        self.assertIn(stage.turn_tip, drawn)
        self.assertTrue(any("удерживайте" in text for text in drawn))

    def test_wait_timeout_is_unconfirmed_and_not_passed(self):
        stage = self.head_stage(aligning=True)
        stage.pointer_eligible = True
        stage.previous_results = "Порог пройден. Курсор включается вручную."
        self.lab.cursor_button.setEnabled(True)
        t0 = 4000.0
        self.neutral_trial(stage, t0)
        t1 = 4200.0
        self.begin(stage, t1)
        self.feed(stage, t1 + 0.10, (np.radians(20.0), 0.0, 0.0))
        self.assertTrue(stage.wait_turn)
        stage.tick(t1 + 8.01)
        self.assertEqual(stage.unconfirmed, [1])
        self.assertFalse(stage.wait_turn)
        self.assertIsNone(stage.since)
        measured = t1 + 9.0
        self.paint(stage, measured)
        yaw = np.radians(6.0)
        for j in range(5):
            self.feed(stage, measured + stage.grace + 0.05 + j * 0.1, (yaw, 0, 0))
        stage.tick(measured + stage.duration + 0.3)
        self.assertEqual(stage.index, 2)
        self.assertTrue(stage.wait_turn)
        self.confirmed_trial(stage, 4400.0, (-yaw, 0, 0))
        stage.tick(4400.0 + 1.0 + stage.duration + 0.3)
        self.assertEqual(stage.index, 3)
        pitch = np.radians(4.5)
        self.confirmed_trial(stage, 4600.0, (0, pitch, 0))
        stage.tick(4600.0 + 1.0 + stage.duration + 0.3)
        self.assertEqual(stage.index, 4)
        self.confirmed_trial(stage, 4800.0, (0, -pitch, 0))
        self.assertTrue(verify(stage.rows))
        self.assertEqual(stage.unconfirmed, [1])
        stage.tick(4800.0 + 1.0 + stage.duration + 0.3)
        self.assertEqual(stage.task, ZOOM_TASK)
        self.assertFalse(self.lab.cursor_button.isEnabled())
        self.assertIn("Курсор выключен: повороты не подтверждены.", stage.previous_results)

    def test_recenter_is_separate_from_turn_measurement(self):
        stage = self.stage(CAL)
        stage.aligning = True
        stage.full_head = False
        stage.turn_start = 5
        stage.targets = TARGETS
        stage.mode = 0
        poses = [(0, 0, 0), (0.10, 0, 0), (-0.10, 0, 0), (0, 0.07, 0), (0, -0.07, 0)]
        stage.groups = [np.tile(self.vector(p), (7, 1)) for p in poses]
        stage.index = 9
        t0 = 6000.0
        self.begin(stage, t0)
        self.feed(stage, t0 + 0.60, (0.10, 0.0, 0.0), full=True)
        self.assertIn("Вернитесь к 0°", stage.turn_tip)
        self.assertEqual(stage.message, "Нужен небольшой поворот, взгляд на точке")
        self.assertEqual(len(stage.groups), 5)
        with patch.object(self.lab, "completed", return_value=None):
            for k in range(6):
                self.feed(stage, t0 + 0.70 + k * 0.13, (0, 0, 0), full=True)
            self.assertEqual(len(stage.groups), 5)
            self.feed(stage, t0 + 0.70 + 6 * 0.13, (0, 0, 0), full=True)
        self.assertEqual(len(stage.groups), 6)
        np.testing.assert_allclose(np.median(stage.groups[-1][:, 4:6], axis=0), [0, 0])

    def test_zoom_failures_are_recorded_and_counted_as_misses(self):
        stage = self.stage(ZOOM_TASK)
        t0 = 7000.0
        self.begin(stage, t0)
        stage.started = t0
        stage.tick(t0 + 1.95)
        self.assertEqual(stage.zoom_trials, [])
        self.assertEqual(stage.message, "Удерживайте взгляд на точке")
        stage.tick(t0 + 4.01)
        self.assertEqual(len(stage.zoom_trials), 1)
        first = stage.zoom_trials[0]
        self.assertEqual(first["target"], ZOOM_POINTS[0])
        self.assertIsNone(first["first"])
        self.assertIsNone(first["final"])
        self.assertAlmostEqual(first["t"], 4.01)
        self.assertEqual(stage.index, 1)
        t1 = 7200.0
        stage.since = t1
        stage.fix = Fixation(t1)
        stage.painted.append((t1, stage.target(0)))
        focus = type(stage.focus)()
        for k in range(5):
            focus.add(t1 + k * 0.11, np.array([0.3, 0.3]))
        stage.focus = focus
        stage.zoom_step(t1 + 0.6)
        self.assertEqual(len(stage.zoom_trials), 2)
        second = stage.zoom_trials[1]
        self.assertEqual(second["target"], ZOOM_POINTS[1])
        np.testing.assert_allclose(second["first"], [0.3, 0.3])
        self.assertIsNone(second["final"])
        self.assertEqual(stage.index, 2)
        target = ZOOM_POINTS[2]
        stage.zoom_trials.append(
            dict(target=target, first=list(target), final=list(target), t=2.0)
        )
        meta = dict(screen=[1000, 800], protocol="test")
        text = zoom_reports(self.lab.history, meta, stage)
        self.assertEqual(len(self.saved), 2)
        (first_meta, first_rows), (final_meta, final_rows) = self.saved
        self.assertEqual(first_meta["captured"], 3)
        self.assertEqual(first_meta["valid_trials"], 2)
        self.assertEqual(final_meta["captured"], 3)
        self.assertEqual(final_meta["valid_trials"], 1)
        self.assertEqual([r["hit"] for r in first_rows], [False, False, True])
        self.assertEqual([r["hit"] for r in final_rows], [False, False, True])
        self.assertEqual([r["pred"] for r in final_rows[:2]], [None, None])
        self.assertIn("1/3", text)


if __name__ == "__main__":
    unittest.main()
