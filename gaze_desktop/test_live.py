"""UI workflow tests. All labelled gaze signals here are synthetic."""
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PyQt6.QtCore import QSettings, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from .app import MainWindow
from .calibration import Calibration
from .live import LiveView, Fixation
from .models import ALGORITHMS, ProfileStore, fit
from .test_models import features, run, SCREEN
from .training import AccuracyRun, GAMES
from .vision import Observation


class FakePointer:
    def __init__(self):
        self.keys = set()
        self.moves = []
        self.clicks = 0

    def key(self, code):
        return code in self.keys

    def move(self, x, y):
        self.moves.append((x, y))

    def click(self):
        self.clicks += 1


def sample(stamp, xy=(.2, .4)):
    return Observation(stamp, features(xy) if xy else None, .99 if xy else 0., False,
                       "Глаза в кадре" if xy else "Лицо потеряно")


class Workflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        settings = QSettings(str(self.root / "settings.ini"), QSettings.Format.IniFormat)
        for obj, value in (("QSettings", settings), ("QStandardPaths.writableLocation", directory.name)):
            patcher = patch("gaze_desktop.app." + obj, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.window = MainWindow(camera_enabled=False)
        self.addCleanup(self.window.close)
        self.window.timer.stop()
        self.window.show()
        self.app.processEvents()

    def test_complete_ui_camera_gate_fit_reload_switch_validate(self):
        w = self.window
        self.assertIsNone(w.profile)
        w.research.mapper.setCurrentIndex(w.research.mapper.findData("pose"))
        self.assertEqual(w.algorithm.currentData(), "pose")
        w.quick_button.click()
        self.assertIsNone(w.surface.target)
        before = w.surface_opened
        now = before
        with patch.object(w, "surface_has_focus", return_value=True):
            w.surface.clock = lambda: now
            for _ in range(10):
                now += .1
                w.latest = sample(now, None)
                w.handle_frame(w.latest)
                w.poll_surface(now)
            self.assertFalse(w.calibration_started)
            for _ in range(1200):
                now += .05
                if w.run.pending_fit:
                    w.run.pending_fit.result(timeout=3)
                w.latest = sample(now, w.surface.target or (.5, .5))
                w.handle_frame(w.latest)
                w.poll_surface(now)
                if w.surface.showing_result:
                    break
        self.assertTrue(w.surface.showing_result)
        self.assertGreater(now - before, 18)
        self.assertEqual(w.run.status, "passed")
        self.assertEqual(len(w.profile.training), 9)
        self.assertEqual(len(w.profile.verification), 5)
        self.assertTrue(w.pointer_button.isEnabled())
        w.close_surface()
        w.profile = None
        w.load_profile()
        self.assertEqual(w.profile.model.algorithm, "pose")
        self.assertEqual(w.profile.validation["count"], 5)
        self.assertIsNone(w.live)
        with patch.object(w, "camera_ready", return_value=True):
            w.research.live_point_button.click()
            self.assertIsNone(w.live.pointer)
            self.assertEqual(w.live.model.algorithm, "pose")
            stamp = time.monotonic()
            w.handle_frame(sample(stamp))
            self.assertIsNotNone(w.live.signal.raw)
            self.assertFalse(w.live.grab().isNull())
            QTest.keyClick(w.live, Qt.Key.Key_Right)
            self.assertEqual(w.live.model.algorithm, "linear")
            self.assertIsNone(w.live.signal.raw)
            w.close_live()
            w.start_accuracy()
        self.assertEqual(w.run.profile.model.algorithm, "linear")
        self.assertEqual(w.profile.model.algorithm, "pose")
        self.assertTrue(set(w.run.targets).isdisjoint(p.xy for p in w.profile.training + w.profile.verification))
        for _ in range(2):
            for _ in w.run.targets:
                start = w.run.started
                w.run.consume(sample(start + .75, None))
                for i in range(9):
                    w.run.consume(sample(start + .8 + .09 * i, w.run.target))
                w.advance_run(start + 1.7)
            if w.run.waiting:
                w.run.advance_pose(w.run.started + 1.)
        w.scoring.result(timeout=8)
        w.advance_run(w.run.started + 2.)
        self.assertIsNone(w.surface)
        report = w.last_accuracy
        self.assertEqual(report["algorithm"], "linear")
        self.assertEqual(report["model_status"], "refit")
        self.assertEqual(set(report["algorithms"]), set(ALGORITHMS))
        self.assertEqual(report["coverage"], {"normal": 6, "head_shift": 6})
        self.assertEqual(report["frame_counts"]["normal"], {"delivered": 60, "valid": 54})
        self.assertEqual(w.profile.model.algorithm, "pose")
        dest = self.root / "report.json"
        with patch("gaze_desktop.app.QFileDialog.getSaveFileName", return_value=(str(dest), "")):
            w.export_report()
        exported = json.loads(dest.read_text(encoding="utf-8"))
        self.assertEqual(exported["accuracy"]["algorithm"], "linear")
        self.assertNotIn('"features"', dest.read_text(encoding="utf-8"))

    def test_visible_stimulus_never_changes_prediction_and_loss_hides_both_dots(self):
        model = run(Calibration.quick(SCREEN, "linear")).model
        view = LiveView(self.window.screen, model, "test")
        self.addCleanup(view.deleteLater)
        view.observe(sample(10), 10.02)
        raw = view.signal.raw
        self.assertIsNotNone(raw)
        for index in range(len(view.targets)):
            view.target_index = index
            view.observe(sample(10.1 + .1*index), 10.12 + .1*index)
            self.assertEqual(view.signal.raw, raw)
        view.observe(sample(11, None), 11)
        self.assertIsNone(view.signal.raw)
        self.assertIsNone(view.signal.smooth)
        self.assertFalse(view.signal.trail)
        view.observe(sample(12), 12)
        view.tick(12.4)
        self.assertIsNone(view.signal.raw)

    def test_global_pointer_starts_paused_releases_and_never_uses_real_input(self):
        model = run(Calibration.quick(SCREEN, "linear")).model
        pointer = FakePointer()
        view = LiveView(self.window.screen, model, "test", pointer=pointer, clicks=True, dwell=400)
        self.addCleanup(view.deleteLater)
        view.observe(sample(10.), 10.)
        self.assertEqual(pointer.moves, [])
        pointer.keys = {0x77}
        view.tick(10.)
        pointer.keys.clear()
        for i in range(1, 21):
            now = 10 + i/10
            view.tick(now)
            view.observe(sample(now), now)
        self.assertEqual(pointer.clicks, 1)
        self.assertTrue(pointer.moves)
        view.observe(sample(12.1, None), 12.1)
        view.tick(13.)
        self.assertTrue(view.paused)
        view.observe(sample(13.1), 13.1)
        self.assertEqual(len(pointer.moves), 20)
        closed = []
        view.closed.connect(lambda: closed.append(True))
        pointer.keys = {0x1B}
        view.tick(13.2)
        self.assertTrue(closed)

    def test_dwell_loss_departure_and_duplicate_samples(self):
        dwell = Fixation(450)
        for t in (0., .2, .2, .3, .4):
            self.assertFalse(dwell.observe((50, 50), t))
        self.assertFalse(dwell.observe(None, .5))
        self.assertFalse(dwell.observe((50, 50), .6))
        self.assertFalse(dwell.observe((120, 10), .7))
        self.assertFalse(dwell.observe((120, 10), .9))
        self.assertFalse(dwell.observe((120, 10), 1.1))
        self.assertTrue(dwell.observe((120, 10), 1.2))
        self.assertFalse(dwell.observe(None, 1.3))
        self.assertFalse(any(dwell.observe((120, 10), 1.4 + i*.1) for i in range(20)))

    def test_switch_games_and_delete_children_without_late_event_filters(self):
        w = self.window
        w.navigate("training")
        for code in GAMES:
            w.start_exercise(code)
            self.app.processEvents()
            self.assertTrue(w.exercise.use_mouse)
            QTest.keyClick(w.exercise, Qt.Key.Key_Escape)
            self.app.processEvents()
            self.assertIsNone(w.exercise)
            w.navigate("research")
            self.app.processEvents()
            w.navigate("training")

    def test_background_comparison_and_filter_switching(self):
        w = self.window
        w.synthetic_button.click()
        self.assertFalse(w.synthetic_button.isEnabled())
        w.synthetic_job.result(timeout=10)
        w.poll()
        self.assertEqual(set(w.last_synthetic), set(ALGORITHMS))
        self.assertTrue(w.synthetic_button.isEnabled())
        view = LiveView(w.screen, run(Calibration.quick(SCREEN, "pose")).model, "test")
        self.addCleanup(view.deleteLater)
        for i in range(len(view.filter_modes)):
            QTest.keyClick(view, Qt.Key.Key_F)
            self.assertIsNone(view.signal.raw)
            view.observe(sample(20 + i), 20 + i)
            np.testing.assert_allclose(view.signal.raw, view.signal.smooth)

    def test_unverified_model_can_only_drive_trial_game_and_diagnostics(self):
        w = self.window
        w.start_calibration("quick")
        cal = w.run
        cal.executor = None
        run(cal, lambda xy: features(xy, .25 if cal.role == "check" else 0.))
        self.assertEqual(cal.status, "failed")
        w.finish_calibration()
        self.assertIsNone(w.profile)
        self.assertFalse(w.pointer_button.isEnabled())
        self.assertTrue(w.live_button.isEnabled())
        w.close_surface()
        w.navigate("training")
        w.mouse_training.setChecked(False)
        with patch.object(w, "camera_ready", return_value=True):
            w.start_exercise("firefly")
        self.assertTrue(w.exercise.trial)
        self.assertFalse(w.exercise.use_mouse)
        self.assertIsNone(w.store.load(w.camera_key, w.size_px, w.screen.name()))
        w.close_exercise()

    def test_pursuit_lag_separate_from_unadjusted_error(self):
        profile = run(Calibration.quick(SCREEN, "linear")).to_profile("camera")
        for follows in (True, False):
            trial = AccuracyRun(profile, SCREEN, 20., moving=True, seed=3)
            for _ in range(2):
                start = trial.started
                for stamp in np.arange(start, start + trial.pursuit_duration, .035):
                    trial.consume(sample(stamp, trial.target_at(stamp - .15) if follows else (.5, .5)))
                trial.tick(start + trial.pursuit_duration + .1)
                trial.advance_pose(start + trial.pursuit_duration + 1.)
            report = trial.report()
            if follows:
                self.assertAlmostEqual(report["pursuit_lag_ms"], 150, delta=25)
                self.assertGreater(report["active_model"]["normal"]["mean_px"], 20)
            else:
                self.assertIsNone(report["pursuit_lag_ms"])

    def test_pose_fit_keeps_second_moments_across_reload_without_video(self):
        profile = run(Calibration(SCREEN, "pose")).to_profile("camera")
        store = ProfileStore(self.root)
        store.save(profile)
        loaded = store.load("camera", SCREEN)
        self.assertEqual(len(loaded.training[0].frames), 1)
        rebuilt = fit(loaded.training, "pose")
        np.testing.assert_allclose(rebuilt.coefficients, profile.model.coefficients, atol=1e-10)
        path = store.path("camera", SCREEN)
        data = json.loads(path.read_text(encoding="utf-8"))
        data["current"]["training"][0]["scatter"][0][0] = -1.
        path.write_text(json.dumps(data), encoding="utf-8")
        self.assertIsNone(store.load("camera", SCREEN))
