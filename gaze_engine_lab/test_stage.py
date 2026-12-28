"""UI state transitions only; these tests cannot establish gaze accuracy."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import unittest
from types import SimpleNamespace
from time import monotonic
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from . import __main__ as ui
from .stage import Stage, CAL, LIVE, SCENARIOS
from .calibration import CHECK, EXTENDED, POSE, PATHS


class StageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.mock = patch.object(ui, "HOME", Path(self.tmp.name))
        self.mock.start()
        self.addCleanup(self.mock.stop)
        self.lab = ui.Lab()
        self.addCleanup(self.lab.close)
        self.lab.show()
        self.lab.history.add = lambda meta, rows: setattr(self, "result", (meta, rows))
        self.profile = {
            "model": dict(center=[0, 0], weights=[[1, 0], [0, 1]], offset=[0, 0]),
            "calibration_s": 12.0,
        }
        self.lab.profile = self.profile

    def stage(self, task, mode=0):
        self.lab.stage = stage = Stage(self.lab, task, mode, self.profile, True)
        stage.showFullScreen()
        self.app.processEvents()
        stage.repaint()
        return stage

    def sample(self, t, x):
        return SimpleNamespace(
            t=t,
            features=x,
            seq=1,
            obs=SimpleNamespace(features=(0.2,) * 10),
            latency=10.0,
            cpu=20.0,
            ram=100.0,
            fps=8.0,
        )

    def test_shortcut_retry_loss_and_cancel(self):
        stage = self.stage(CAL, 1)
        stage.tick(stage.since + 12)
        self.assertTrue(stage.retry)
        QTest.keyClick(stage, Qt.Key.Key_Space)
        self.assertFalse(stage.retry)
        self.assertEqual(stage.index, 0)
        QTest.keyClick(stage, Qt.Key.Key_Escape)
        self.assertIsNone(self.lab.stage)
        self.assertFalse(self.lab.path().exists())

    def test_all_experiments_unclipped_and_no_training(self):
        for scenario in SCENARIOS:
            stage = self.stage(scenario)
            for i in range(len(stage.targets)):
                self.app.processEvents()
                stage.repaint()
                stage.since -= stage.grace + 0.1
                stage.consume(self.sample(monotonic(), np.array([1.7, -0.5])))
                stage.tick(stage.since + stage.duration + 1)
            meta, rows = self.result
            self.assertEqual(len(rows), len(stage.targets))
            self.assertTrue(all(r["pred"] == [1.7, -0.5] and not r["hit"] for r in rows))
            self.assertFalse(self.lab.path().exists())

    def test_live_loss_clears_both_dots(self):
        stage = self.stage(LIVE)
        stage.consume(self.sample(monotonic(), np.array([0.33, 0.2])))
        self.assertIsNotNone(stage.raw)
        stage.consume(self.sample(monotonic(), None))
        self.assertIsNone(stage.raw)
        self.assertIsNone(stage.filtered)

    def test_independent_coordinates(self):
        self.assertFalse(set(CHECK) & set(EXTENDED + POSE))
        for a, b in PATHS:
            axis = 0 if a[0] == b[0] else 1
            self.assertFalse(any(xy[axis] == a[axis] for xy in CHECK))

    def test_hidden_stage_never_collects(self):
        stage = self.stage(SCENARIOS[2])
        stage.since -= 2
        stage.hide()
        stage.consume(self.sample(monotonic(), np.array([0.4, 0.4])))
        self.assertFalse(stage.rows)

    def test_relative_mode_uses_only_preceding_center(self):
        from .precision import RELATIVE
        stage=self.stage(RELATIVE)
        start=monotonic()
        stage.since=stage.fix.start=stage.fix.last=start
        for i in range(7):
            t=start+.62+i*.13
            with patch("gaze_engine_lab.stage.monotonic",return_value=t+.01):
                stage.consume(self.sample(t,np.array([.65,.3])))
        self.assertFalse(stage.anchoring)
        self.assertEqual(stage.rows,[])
        stage.repaint()
        stage.since-=1.
        stage.consume(self.sample(monotonic(),np.array([.8,.7])))
        np.testing.assert_allclose(stage.rows[0]["pred"],[.65,.9])
        self.assertEqual(next(iter(stage.comparison.values()))[0]["pred"],[.8,.7])
        np.testing.assert_allclose(stage.comparison["Привязка только X"][0]["pred"],[.65,.7])
        np.testing.assert_allclose(stage.comparison["Привязка только Y"][0]["pred"],[.8,.9])

    def test_partial_head_validation_never_unlocks_pointer(self):
        stage = self.stage(SCENARIOS[0])
        stage.personal = stage.aligning = True
        stage.profile = dict(self.profile, model={"head": {}}, head_fit="full", alignment_s=30)
        with patch.object(ui, "paired_reports", return_value=(True, "ok")):
            self.lab.completed(stage)
        self.assertEqual(stage.task, ui.HEAD_TEST)
        self.assertFalse(self.lab.cursor_button.isEnabled())
        QTest.keyClick(stage, Qt.Key.Key_Escape)
        self.assertIsNone(self.lab.stage)
        self.assertFalse(self.lab.cursor_button.isEnabled())

    def test_bad_fit_keeps_previous_profile_and_releases_stage(self):
        stage = self.stage(CAL)
        stage.personal = True
        self.lab.cursor_button.setEnabled(True)
        with patch.object(ui, "fit_personal", side_effect=ValueError("Плохая фиксация")), \
                patch.object(ui.QMessageBox, "warning") as warn:
            self.lab.completed(stage)
        warn.assert_called_once()
        self.assertIsNone(self.lab.stage)
        self.assertIs(self.lab.profile, self.profile)
        self.assertFalse(self.lab.cursor_button.isEnabled())
        self.assertFalse(self.lab.path().exists())

    def test_virtual_exercise_does_not_arm_system_cursor(self):
        from .pilot import Pilot
        self.lab.engine.setCurrentText(ui.PERSONAL)
        self.lab.profile = dict(self.profile, key=self.lab.key())
        self.lab.latest = self.sample(monotonic(), np.array([.5,.5]))
        self.lab.worker = object()
        self.addCleanup(setattr, self.lab, "worker", None)
        self.lab.timer.stop()
        with patch.object(ui, "Pointer") as system_pointer:
            self.lab.pilot_button.click()
            self.assertIsInstance(self.lab.stage, Pilot)
            self.app.processEvents()
            QTest.keyClick(self.lab.stage, Qt.Key.Key_Escape)
            self.assertIsNone(self.lab.stage)
            self.assertFalse(self.lab.cursor_button.isEnabled())
            system_pointer.assert_not_called()

    def test_13_fixations_save_only_after_last(self):
        self.lab.mode.setCurrentIndex(1)
        stage = self.stage(CAL, 1)
        for i in range(13):
            self.app.processEvents()
            stage.repaint()
            self.assertFalse(self.lab.path().exists())
            start = monotonic()
            stage.since = stage.fix.start = stage.fix.last = start
            for frame in range(7):
                t = start + 0.61 + frame * 0.13
                with patch("gaze_engine_lab.stage.monotonic", return_value=t + 0.01):
                    stage.consume(self.sample(t, np.array([i % 4, i // 4], float)))
        self.assertEqual(len(stage.groups), 13)
        self.assertTrue(self.lab.path().exists())
