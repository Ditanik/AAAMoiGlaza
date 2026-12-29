"""Synthetic samples test the UI protocol independently of velocity tuning."""

import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QWidget

from .pilot import CENTER, Pilot, TARGETS
from .steering import Steering


class Owner(QWidget):
    def __init__(self):
        super().__init__()
        self.stage = None
        self.result = None

    def key(self):
        return dict(screen=[1920, 1080], engine="Тест", protocol="Тестовый")

    def pilot_done(self, meta, rows):
        self.result = (meta, rows, self.stage)


class SteeringStub:
    def __init__(self, screen, origin, start):
        self.screen, self.origin = screen, origin
        self.position = np.array(start)
        self.state = "Тест"
        self.inputs = []

    def update(self, t, raw):
        self.inputs.append(None if raw is None else tuple(raw))
        return self.position

    def tick(self, t):
        return self.position

    def recenter(self, origin):
        self.origin = origin


class PilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.clock = 100.
        self.owner = Owner()
        self.addCleanup(self.owner.close)
        self.owner.show()
        timer = patch("gaze_engine_lab.pilot.monotonic", side_effect=lambda: self.clock)
        controller = patch("gaze_engine_lab.pilot.Steering", SteeringStub)
        for mock in (timer, controller):
            mock.start()
            self.addCleanup(mock.stop)
        profile = {"model": dict(center=[0, 0], weights=[[1, 0], [0, 1]], offset=[0, 0])}
        self.pilot = self.owner.stage = Pilot(self.owner, profile)
        self.pilot.showFullScreen()
        self.app.processEvents()
        self.pilot.repaint()

    def sample(self, t, gaze=(.64, .31), geometry=(.2,) * 10, *, lag=.01):
        self.clock = t + lag
        self.pilot.consume(SimpleNamespace(t=t, features=gaze, obs=SimpleNamespace(features=geometry)))

    def acquire_center(self, gaze=(.64, .31)):
        self.pilot.repaint()
        start = self.pilot.fix.start
        for i in range(7):
            self.sample(start + .60 + .13 * i, gaze)
        self.assertFalse(self.pilot.capturing_center)
        self.pilot.repaint()

    def test_center_requires_fresh_stable_samples_and_uses_unclipped_predictions(self):
        start = self.pilot.started
        for i in range(7):
            self.sample(start + .60 + .13 * i, lag=.30)
        self.assertIsNone(self.pilot.steering)
        for i in range(7):
            self.sample(start + 2. + .13 * i, geometry=(.10 + .10 * (i % 2),) * 10)
        self.assertIsNone(self.pilot.steering)
        QTest.keyClick(self.pilot, Qt.Key.Key_Space)
        self.acquire_center((1.2, -.3))
        steering = self.pilot.steering
        self.assertEqual(steering.origin, (1.2, -.3))
        self.assertEqual(steering.screen, (1920, 1080))
        np.testing.assert_array_equal(steering.position, CENTER)
        self.sample(self.clock + .05, (1.7, -.5))
        self.assertEqual(steering.inputs, [(1.7, -.5)])

    def test_dwell_uses_elapsed_and_distinct_samples_and_resets_outside(self):
        self.acquire_center()
        steering = self.pilot.steering
        target = np.array(TARGETS[0])
        start = self.pilot.attempt_since
        steering.position = target + np.array([71 / 1920, 0])
        self.sample(start + .05)
        self.assertEqual(self.pilot.dwell_samples, 0)
        steering.position = target + np.array([0, 69 / 1080])
        for dt in (.10, .15, .20, .25, .25):
            self.sample(start + dt)
        self.assertEqual(self.pilot.dwell_samples, 4)
        self.assertFalse(self.pilot.rows)
        steering.position = target + np.array([0, 71 / 1080])
        self.pilot.tick(start + .26)
        self.assertEqual(self.pilot.dwell_samples, 0)
        steering.position = target + np.array([0, 69 / 1080])
        for dt in (.30, .45, .60):
            self.sample(start + dt)
        self.pilot.tick(start + .75)
        self.assertFalse(self.pilot.rows)
        self.sample(start + .76)
        row = self.pilot.rows[0]
        self.assertTrue(row["hit"])
        self.assertEqual(row["pred"], steering.position.tolist())
        self.assertNotEqual(row["target"], row["pred"])

    def test_loss_resets_dwell_and_space_replaces_center(self):
        self.acquire_center()
        steering = self.pilot.steering
        steering.position = np.array(TARGETS[0])
        start = self.pilot.attempt_since
        self.sample(start + .10)
        self.sample(start + .20, gaze=None)
        self.assertEqual(self.pilot.dwell_samples, 0)
        self.assertIsNone(steering.inputs[-1])
        self.clock = start + .46
        self.pilot.tick(self.clock)
        self.assertTrue(self.pilot.lost)
        self.sample(start + .50)
        self.assertEqual(len(steering.inputs), 2)
        QTest.keyClick(self.pilot, Qt.Key.Key_Space)
        self.acquire_center((.7, .4))
        self.assertEqual(steering.origin, (.7, .4))
        np.testing.assert_array_equal(steering.position, TARGETS[0])
        self.assertEqual(self.pilot.attempt_since, start)
        self.assertFalse(self.pilot.rows)

    def test_loss_recovers_from_fresh_frames_even_away_from_center(self):
        self.acquire_center()
        start = self.pilot.attempt_since
        self.clock = start+.4
        self.pilot.tick(self.clock)
        self.assertTrue(self.pilot.lost)
        for dt in (.5,.6,.7):
            self.sample(start+dt,(.64,.7))
        self.assertFalse(self.pilot.lost)
        self.assertFalse(self.pilot.steering.inputs)

    def test_real_controller_moves_left_then_brakes_at_center(self):
        with patch("gaze_engine_lab.pilot.Steering", Steering):
            self.acquire_center()
        start = self.pilot.attempt_since
        steering = self.pilot.steering
        for i in range(1, 25):
            t = start + i * .05
            gaze = (.24, .31) if steering.position[0] > .25 else (.64, .31)
            self.sample(t, gaze)
            if self.pilot.rows:
                break
            self.pilot.tick(self.clock)
        row, = self.pilot.rows
        self.assertTrue(row["hit"])
        self.assertLess(row["pred"][0], .25)
        self.assertEqual(row["pred"][1], .50)
        np.testing.assert_array_equal(steering.velocity, [0., 0.])

    def test_six_attempts_with_failures_report_once_after_close(self):
        self.acquire_center()
        for trial, target in enumerate(TARGETS):
            start = self.pilot.attempt_since
            if trial == 0:
                self.pilot.steering.position = np.array(target)
                for dt in (.05, .20, .35, .51):
                    self.sample(start + dt)
            else:
                if trial != 1:
                    self.sample(start + .05)
                self.clock = start + 12.
                self.pilot.tick(self.clock)
            if trial + 1 < len(TARGETS):
                if self.pilot.lost:
                    QTest.keyClick(self.pilot, Qt.Key.Key_Space)
                    self.acquire_center()
                self.pilot.repaint()
        meta, rows, stage_at_callback = self.owner.result
        self.assertIsNone(stage_at_callback)
        self.assertFalse(self.pilot.isVisible())
        self.assertEqual([row["trial"] for row in rows], list(range(6)))
        self.assertEqual([row["target"] for row in rows], [list(t) for t in TARGETS])
        self.assertEqual([row["hit"] for row in rows], [True] + [False] * 5)
        self.assertEqual([row["elapsed_s"] for row in rows[1:]], [12.] * 5)
        self.assertIsNone(rows[1]["pred"])
        self.assertEqual(meta["unit"], "attempt")
        self.assertEqual(meta["scenario"], "Указатель по направлению")
        self.assertEqual(meta["selection_accuracy"], 1 / 6)
        self.assertEqual((meta["expected_trials"], meta["captured"], meta["valid_trials"]), (6, 6, 5))
        self.assertIsNone(meta["duration_s"])
        self.assertGreaterEqual(meta["wall_s"], 60.)
        self.pilot.tick(self.clock)
        self.assertIs(self.owner.result[1], rows)

    def test_escape_cancels(self):
        QTest.keyClick(self.pilot, Qt.Key.Key_Escape)
        self.assertIsNone(self.owner.stage)
        self.assertIsNone(self.owner.result)

    def test_vertical_setup_does_not_consume_attempts_and_restores_weak_down(self):
        p = self.pilot
        p.tune_y = SimpleNamespace(isChecked=lambda:True)
        with patch("gaze_engine_lab.pilot.Steering", Steering):
            self.acquire_center((.5,.5))
        for y in (.2,.61):
            p.repaint()
            self.assertIsNone(p.attempt_since)
            start = p.v_since
            for i in range(7):
                self.sample(start+.5+i*.1,(.5,y))
                p.tick(self.clock)
        self.assertIsNone(p.vertical)
        self.assertFalse(p.rows)
        self.assertGreater(p.steering.vertical_gains[1],1.5)
        p.repaint()
        start = p.attempt_since
        for i in range(1,11):
            self.sample(start+i*.1,(.5,.61))
        self.assertGreater(p.steering.position[1],.57)
        self.sample(start+1.1,(.5,.5))
        np.testing.assert_array_equal(p.steering.velocity,[0.,0.])

    def test_vertical_setup_can_be_skipped(self):
        p = self.pilot
        p.tune_y = SimpleNamespace(isChecked=lambda:True)
        self.acquire_center()
        QTest.keyClick(p,Qt.Key.Key_Return)
        p.repaint()
        self.assertIsNone(p.vertical)
        self.assertIsNotNone(p.attempt_since)

    def test_deactivation_cancels_even_during_center_capture(self):
        QApplication.sendEvent(self.pilot, QEvent(QEvent.Type.WindowDeactivate))
        self.assertIsNone(self.owner.stage)
        self.assertIsNone(self.owner.result)
