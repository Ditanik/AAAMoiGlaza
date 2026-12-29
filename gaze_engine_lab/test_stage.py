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
from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtTest import QTest
from . import __main__ as ui
from .stage import Stage, CAL, LIVE, SCENARIOS
from .calibration import CHECK, EXTENDED, GRID, POSE, PATHS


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
        with patch.object(Path,"home",return_value=Path(self.tmp.name)):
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

    def test_flight_and_settling_are_never_training_data(self):
        self.lab.engine.setCurrentText(ui.PERSONAL)
        self.lab.mode.setCurrentText(ui.seating.ROUTE)
        path = self.lab.path()
        self.lab.stimulus.setCurrentIndex(2)
        self.assertEqual(self.lab.path(), path)
        stage = self.stage(CAL,5)
        stage.groups.append(np.full((8,71),.2))
        stage.advance()
        stage.repaint()
        stage.consume(self.sample(monotonic(),np.full(71,.2)))
        self.assertIsNone(stage.since)
        stage.flight_start -= 1
        stage.repaint()
        stage.consume(self.sample(stage.since+.4,np.full(71,.2)))
        self.assertFalse(stage.fix.window)
        stage.consume(self.sample(stage.since+.6,np.full(71,.2)))
        self.assertEqual(len(stage.fix.window),1)
        stage.close()

    def test_selected_theme_reaches_painter(self):
        self.lab.engine.setCurrentText(ui.PERSONAL)
        for index,theme in ((1,"trail"),(2,"blocks")):
            self.lab.stimulus.setCurrentIndex(index)
            # Never keep a QPainter alive after its widget's paintEvent.
            styles = []
            with patch("gaze_engine_lab.stimulus.draw", new=lambda *args: styles.append(args[3])):
                stage = self.stage(CAL,4)
                self.assertEqual(styles[-1],theme)
                stage.close()

    def test_long_route_saves_separately_and_checks_without_learning(self):
        from .test_seating import samples
        self.lab.engine.setCurrentText(ui.PERSONAL)
        original = self.lab.path()
        self.lab.mode.setCurrentText(ui.seating.ROUTE)
        self.assertNotEqual(original,self.lab.path())
        stage = self.stage(CAL,5)
        stage.groups = samples(self.lab.gf.isChecked())
        row = stage.groups[0][0]
        with patch.object(self.lab,"train_net") as learn:
            self.lab.completed(stage)
            self.assertEqual(stage.task,SCENARIOS[0])
            self.assertEqual(stage.targets,CHECK*2)
            self.assertIn("seating", self.lab.profile["model"])
            stage.repaint()
            stage.since -= stage.grace+.1
            stage.consume(self.sample(monotonic(),row))
            self.assertTrue(stage.rows[0]["seat_ok"])
            self.assertIn("Без поправки на смещение",stage.comparison)
            learn.assert_called_once()
            self.assertFalse(original.exists())
        stage.close()

    def test_redo_only_current_posture(self):
        self.lab.engine.setCurrentText(ui.PERSONAL)
        self.lab.mode.setCurrentText(ui.seating.ROUTE)
        stage = self.stage(CAL,5)
        stage.index = 13
        stage.groups = list(range(13))
        QTest.keyClick(stage,Qt.Key.Key_Backspace)
        self.assertEqual(stage.index,9)
        self.assertEqual(stage.groups,list(range(9)))
        self.assertFalse(self.lab.path().exists())
        stage.close()

    def test_long_route_fallback_runs_ordinary_independent_check(self):
        from .test_seating import samples
        self.lab.engine.setCurrentText(ui.PERSONAL)
        self.lab.mode.setCurrentText(ui.seating.ROUTE)
        stage = self.stage(CAL, 5)
        stage.groups = samples(self.lab.gf.isChecked())[:len(GRID)] * len(ui.seating.CUES)
        row = stage.groups[0][0]
        with patch.object(self.lab, "train_net") as learn, \
                patch.object(ui.QMessageBox, "warning") as warn:
            self.lab.completed(stage)
        warn.assert_not_called()
        learn.assert_called_once()
        profile = self.lab.profile
        self.assertIsNotNone(profile)
        self.assertNotIn("seating", profile["model"])
        self.assertFalse(stage.seated)
        self.assertEqual(stage.targets, CHECK)
        stage.repaint()
        stage.since -= stage.grace + .1
        stage.consume(self.sample(monotonic(), row))
        self.assertIsNotNone(stage.rows[0]["pred"])
        self.assertNotIn("seat_ok", stage.rows[0])
        stage.close()
        standalone = Stage(self.lab, SCENARIOS[0], 5, profile, True)
        self.assertFalse(standalone.seated)
        self.assertEqual(standalone.targets, CHECK)
        standalone.close()

    def test_focus_loss_pauses_both_personal_routes_with_progress(self):
        self.lab.engine.setCurrentText(ui.PERSONAL)
        for mode in (4, 5):
            with self.subTest(mode=mode):
                self.lab.mode.setCurrentIndex(mode)
                stage = self.stage(CAL, mode)
                stage.groups.append(np.full((7, 71), .2))
                stage.advance()
                stage.repaint()
                with patch.object(stage, "isActiveWindow", return_value=False):
                    stage.changeEvent(QEvent(QEvent.Type.ActivationChange))
                self.assertTrue(stage.paused)
                self.assertIs(self.lab.stage, stage)
                self.assertEqual(stage.index, 1)
                self.assertEqual(len(stage.groups), 1)
                self.assertIsNone(stage.since)
                stage.close()

    def test_long_route_real_capture_gates_and_paired_validation(self):
        from .test_seating import samples
        self.lab.engine.setCurrentText(ui.PERSONAL)
        self.lab.mode.setCurrentText(ui.seating.ROUTE)
        self.lab.timer.stop()
        groups = samples(self.lab.gf.isChecked())
        now = monotonic()
        reports = {}
        self.lab.history.add = lambda meta,rows: reports.update({meta["engine"]: (meta,rows)})
        with patch("gaze_engine_lab.stage.monotonic",side_effect=lambda: now), \
                patch.object(ui.QMessageBox,"information") as results:
            stage = self.stage(CAL,5)
            QTest.keyClick(stage,Qt.Key.Key_P)
            stage.repaint()
            self.assertIsNone(stage.since)
            QTest.keyClick(stage,Qt.Key.Key_P)
            for i,g in enumerate(groups):
                stage.repaint()
                self.assertEqual(stage.index,i)
                for j in range(7):
                    now = stage.since+.60+j*.13
                    sample = self.sample(now,g[j])
                    sample.obs.features = tuple(g[j,:10])
                    stage.consume(sample)
            self.assertEqual(stage.task,SCENARIOS[0])
            saved = self.lab.path().read_bytes()
            for i,block in enumerate(ui.seating.CHECK_POSES):
                stage.repaint()
                for j in range(10):
                    now = stage.since+stage.grace+.1+j*.13
                    sample = self.sample(now,groups[block*9][0])
                    sample.obs.features = tuple(sample.features[:10])
                    stage.consume(sample)
                now = stage.since+stage.duration+.3
                stage.tick(now)
            results.assert_called_once()
            self.assertEqual(self.lab.path().read_bytes(),saved)
            meta, rows = reports["Мой взгляд · фильтр"]
            self.assertTrue(meta["pose_verified"])
            self.assertEqual(meta["valid_trials"],18)
            self.assertEqual(len(rows),180)
            self.assertFalse(self.lab.cursor_button.isEnabled())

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

    def test_live_center_is_reversible_and_never_saved(self):
        self.lab.engine.setCurrentText(ui.PERSONAL)
        stage = self.stage(LIVE)
        QTest.keyClick(stage,Qt.Key.Key_Space)
        start = stage.live_fix.start
        for i in range(8):
            t = start+.61+i*.13
            with patch("gaze_engine_lab.stage.monotonic",return_value=t+.01):
                stage.consume(self.sample(t,np.array([.62,.44])))
        self.assertIsNone(stage.live_fix)
        np.testing.assert_allclose(stage.raw,[.5,.5])
        QTest.keyClick(stage,Qt.Key.Key_Backspace)
        np.testing.assert_array_equal(stage.live_offset,[0,0])
        self.assertFalse(self.lab.path().exists())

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

    def test_practice_f6_locked_and_blink_off_by_default(self):
        from .directional import Practice
        self.lab.timer.stop()
        self.lab.engine.setCurrentText(ui.PERSONAL)
        self.lab.profile = dict(self.profile,key=self.lab.key())
        self.lab.latest = self.sample(monotonic(),np.array([.5,.5]))
        self.lab.worker = object()
        self.addCleanup(setattr,self.lab,"worker",None)
        with patch.object(self.lab,"trial") as trial:
            self.lab.begin(ui.PRACTICE)
            stage = self.lab.stage
            self.assertIsInstance(stage,Practice)
            self.app.processEvents()
            self.assertEqual(stage.duration,0)
            QTest.keyClick(stage,Qt.Key.Key_F6)
            trial.assert_not_called()
            QTest.keyClick(stage,Qt.Key.Key_Escape)
            self.assertIsNone(self.lab.stage)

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
                    stage.consume(self.sample(t, np.array([i % 4, i // 4] + [0] * 8, float)))
        self.assertEqual(len(stage.groups), 13)
        self.assertTrue(self.lab.path().exists())
