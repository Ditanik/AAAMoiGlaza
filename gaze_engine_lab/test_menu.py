import os
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from PyQt6.QtTest import QTest
from PyQt6.QtCore import Qt
from . import __main__ as ui
from . import transfer
from .test_personal import features


class MenuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = ui.QApplication.instance() or ui.QApplication([])

    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(ui,"HOME",self.home))
        self.enterContext(patch.object(Path,"home",return_value=self.home))
        self.window = ui.Lab()
        self.addCleanup(self.window.close)
        self.window.engine.setCurrentText(ui.PERSONAL)
        self.window.timer.stop()
        self.window.show()
        self.app.processEvents()

    def test_mouse_games_run_without_camera_or_profile(self):
        w = self.window
        w.tabs.setCurrentWidget(w.games)
        for blocks,button in ((False,w.ball),(True,w.blocks)):
            button.click()
            self.app.processEvents()
            stage = w.stage
            self.assertTrue(stage.isFullScreen())
            self.assertEqual(stage.blocks,blocks)
            self.assertTrue(stage.mouse)
            self.assertIsNone(w.worker)
            if blocks:
                QTest.keyClick(stage,Qt.Key.Key_Space)
                self.assertNotEqual(stage.game.state,"serve")
            else:
                start = stage.x
                stage.tick(stage.last_tick+.05)
                self.assertNotEqual(stage.x,start)
            QTest.keyClick(stage,Qt.Key.Key_Escape)
            self.assertIsNone(w.stage)
            self.assertIn("Рекомендация:",w.game_summary.text())
            self.assertIn("Блоки:" if blocks else "Сопровождение:",w.game_summary.text())
        self.assertFalse(w.path().exists())

    def profile_for_training(self):
        from .personal import fit_personal,TRAIN
        from .test_personal import calibration_groups
        w = self.window
        w.gf.setChecked(False)
        w.save_profile(dict(model=fit_personal(calibration_groups(False),TRAIN,False),
                            key=w.key(),calibration_s=30))
        w.worker = SimpleNamespace(error=None,is_alive=lambda:True)
        self.addCleanup(setattr,w,"worker",None)
        w.latest = SimpleNamespace(t=monotonic(),features=features((.5,.5),False))
        return w

    def test_append_restore_and_cancel(self):
        from .personal import TRAIN,estimate
        from .head import mismatch
        w = self.profile_for_training()
        original = w.profile
        with patch.object(ui.QMessageBox,"question",return_value=ui.QMessageBox.StandardButton.No):
            w.calibrate.click()
            self.assertIsNone(w.stage)
        w.profile = dict(w.profile,model=dict(w.profile["model"],
            edge_map=[[.55,.45],[1.,1.],[1.,1.]],session_pose=[0,0,0,0,0,.24]))
        w.add_pose.click()
        stage = w.stage
        def nearer(t):
            x = features(np.array(t)+[.11,-.10],False)
            x[9] = .31
            return x
        stage.groups = [np.tile(nearer(t),(8,1)) for t in TRAIN]
        w.completed(stage)
        self.assertIn("sessions",w.profile["model"])
        self.assertEqual(stage.before_append,original["model"])
        stage.close()
        w.load()
        model = w.profile["model"]
        self.assertNotIn("edge_map",model)
        self.assertNotIn("session_pose",model)
        for t in [(.37,.28),(.73,.65)]:
            self.assertFalse(mismatch(model,nearer(t)))
            np.testing.assert_allclose(estimate(model,nearer(t)),t,atol=.025)
            np.testing.assert_allclose(estimate(model,features(t,False)),t,atol=.025)
        with patch.object(ui.QMessageBox,"question",return_value=ui.QMessageBox.StandardButton.Yes):
            w.rollback.click()
        self.assertEqual(w.profile,original)

    def test_game_consent_learns_only_after_confirmation(self):
        from .game_fit import prepare
        w = self.profile_for_training()
        w.game_key = w.key()
        w.game_input.setCurrentIndex(2)
        before = w.path().read_bytes()
        samples = [(features((x,y),False),(x,y)) for x in (.22,.42,.76)
                   for y in (.22,.42,.76) for _ in range(10)]
        with self.assertRaises(ValueError):
            prepare(samples[:30],w.profile["model"])
        with self.assertRaisesRegex(ValueError,"Нет примеров"):
            prepare([],w.profile["model"])
        with patch.object(ui.QMessageBox,"information"),patch.object(ui.QMessageBox,"question") as ask:
            ask.return_value = ui.QMessageBox.StandardButton.No
            w.review_game(samples)
            self.assertFalse(w.net_path().exists())
            ask.return_value = ui.QMessageBox.StandardButton.Yes
            w.review_game(samples)
            self.assertEqual(w.net.count,1)
            self.assertFalse(w.use_net.isChecked())
            w.use_net.setChecked(True)
            with patch("gaze_engine_lab.neural.learn",side_effect=OSError("test")):
                w.review_game(samples)
            self.assertTrue(w.use_net.isChecked())
            self.assertEqual(w.path().read_bytes(),before)

    def test_autopaddle_covers_enough_of_full_hd_for_training(self):
        from .arcade import Breakout,STEP
        from .game_fit import prepare
        w = self.profile_for_training()
        game = Breakout()
        game.serve()
        samples = []
        for i in range(60*240):
            game.step(STEP,game.training_aim(),False)
            if i%20==0:
                xy = (.5+(game.x-480)*1.6875/1920,game.y/640)
                samples.append((features(xy,False),xy))
        groups,targets = prepare(samples,w.profile["model"])
        self.assertGreaterEqual(len(groups),9)
        self.assertGreater(np.ptp(targets,axis=0).min(),.35)

    def test_game_training_start_and_decline_both_games(self):
        w = self.profile_for_training()
        w.game_input.setCurrentIndex(2)
        with patch.object(ui.QMessageBox,"question") as ask,patch.object(w,"review_game") as review:
            for button in (w.ball,w.blocks):
                w.latest.t = monotonic()
                ask.return_value = ui.QMessageBox.StandardButton.No
                button.click()
                self.assertIsNone(w.stage)
                ask.return_value = ui.QMessageBox.StandardButton.Yes
                button.click()
                self.assertTrue(w.stage.training)
                QTest.keyClick(w.stage,Qt.Key.Key_Escape)
                self.assertIsNone(w.stage)
            self.assertEqual(review.call_count,2)
            self.assertFalse(w.net_path().exists())

    def test_restore_never_arms_input(self):
        w = self.window
        w.camera.setValue(3)
        w.mode.setCurrentText(ui.seating.ROUTE)
        w.stimulus.setCurrentIndex(2)
        w.learning.setChecked(True)
        w.gesture.setCurrentIndex(2)
        w.remember_setup()
        other = ui.Lab()
        self.addCleanup(other.close)
        other.restore_setup()
        self.assertEqual(other.path(),w.path())
        self.assertEqual(other.stimulus.currentIndex(),2)
        self.assertFalse(other.learning.isChecked())
        self.assertEqual(other.gesture.currentIndex(),0)
        self.assertIsNone(other.pointer)

    def test_disconnect_does_not_close_mouse_game(self):
        w = self.window
        w.worker = SimpleNamespace(error="test",is_alive=lambda:False)
        w.blocks.click()
        w.poll()
        self.assertIsNone(w.worker)
        self.assertTrue(w.stage.isVisible())
        w.stage.close()

    def test_no_gaze_game_without_profile(self):
        w = self.window
        w.game_input.setCurrentIndex(1)
        with patch.object(ui.QMessageBox,"information") as note:
            w.ball.click()
            note.assert_called_once()
        self.assertIsNone(w.stage)

    def test_stopped_camera_and_mismatched_pose_block_gaze_start(self):
        w = self.window
        w.game_input.setCurrentIndex(1)
        w.worker = SimpleNamespace(error="lost",is_alive=lambda:True)
        self.addCleanup(setattr,w,"worker",None)
        w.latest = SimpleNamespace(t=monotonic(),features=features((.5,.5),False))
        w.profile = dict(key=w.key(),model={})
        with patch.object(ui.QMessageBox,"information") as note, patch.object(ui,"mismatch",return_value="pose"):
            w.ball.click()
            self.assertIsNone(w.stage)
            w.worker.error = None
            w.blocks.click()
            self.assertIsNone(w.stage)
            self.assertEqual(note.call_count,2)
            self.assertEqual(note.call_args.args[-1],"pose")

    def test_training_toggle_preserves_manual_mix_for_same_profile(self):
        w = self.window
        with patch("gaze_engine_lab.neural.load",return_value=SimpleNamespace(count=1)):
            w.refresh_net()
            w.use_net.setChecked(True)
            w.learning.setChecked(True)
            self.assertTrue(w.use_net.isChecked())
            w.mode.setCurrentText(ui.seating.ROUTE)
            self.assertFalse(w.use_net.isChecked())

    def test_five_fixations_never_replace_personal_model(self):
        w = self.window
        base = {k:np.random.default_rng(42).normal(size=s).tolist() for k,s in transfer.SHAPES.items()}
        base.update(source="MPIIFaceGaze-V1",scale=[.1]*10,mean=[0.]*10)
        (self.home/transfer.FILENAME).write_text(json.dumps(base),encoding="utf-8")
        w.worker = object()
        self.addCleanup(setattr,w,"worker",None)
        w.latest = SimpleNamespace(t=monotonic(),features=features((.5,.5),False))
        w.quick_check()
        stage = w.stage
        self.assertEqual(len(stage.targets),5)
        anchors = set(stage.targets)
        stage.groups = [np.tile(features(x,False),(8,1)) for x in stage.targets]
        w.completed(stage)
        self.assertEqual(len(stage.targets),9)
        self.assertTrue(anchors.isdisjoint(stage.targets))
        self.assertFalse(stage.groups)
        self.app.processEvents()
        stage.repaint()
        stage.since -= stage.grace+.1
        stage.consume(SimpleNamespace(t=monotonic(),features=w.latest.features,
            obs=SimpleNamespace(features=tuple(w.latest.features[:10])),latency=5,cpu=5,ram=20,fps=10))
        self.assertEqual(len(stage.rows),1)
        with patch.object(ui.QMessageBox,"information"):
            stage.index = len(stage.targets)-1
            stage.advance()
        self.assertIsNone(w.stage)
        self.assertFalse(w.path().exists())
        self.assertFalse(w.cursor_button.isEnabled())
        self.assertEqual(len(list(w.history.directory.glob("run-*.json"))),1)

    def test_invalid_transfer_rejected(self):
        with self.assertRaises(ValueError):
            transfer.validate({"source":"MPIIFaceGaze-V1","mean":[float("nan")]*10})

    def test_practice_reanchors_pose_and_responds_to_downward_gaze(self):
        from .directional import Practice
        from .personal import fit_personal,TRAIN
        from .test_personal import calibration_groups
        from .head import mismatch
        model = fit_personal(calibration_groups(False),TRAIN,False)
        w = self.window
        w.hold_radius.setValue(0)  # legacy center-braking mode
        now = 100.
        with patch("gaze_engine_lab.directional.monotonic",lambda:now), \
             patch("gaze_engine_lab.pilot.monotonic",lambda:now):
            p = w.stage = Practice(w,dict(model=model),.5,0)
            p.showFullScreen()
            self.app.processEvents()
            p.repaint()
            def look(y,opening,dx=.10):
                nonlocal now
                now += .10
                x = features((.5,y),False)
                x[7] = dx
                self.assertTrue(mismatch(model,x))
                p.consume(SimpleNamespace(t=now,features=x,obs=SimpleNamespace(features=x[:10]),
                                          aperture=(opening,opening)))
                p.tick(now)
                p.repaint()
            for _ in range(15):
                look(.5,.22)
            self.assertIsNotNone(p.vertical)
            for y in (.22,.65):
                for _ in range(11):
                    look(y,.22 if y<.5 else .13)
            self.assertIsNone(p.vertical)
            for _ in range(10):
                look(.65,.13)
            self.assertGreater(p.drive.steer.position[1],.55)
            look(.5,.22)
            self.assertTrue(p.drive.ready)
            look(.65,.13,-.11)
            self.assertEqual(p.drive.steer.state,"Нет взгляда")
            self.assertIsNone(w.pointer)
            p.close()

    def test_refine_is_session_only_and_measures_on_unseen_points(self):
        from .personal import fit_personal,TRAIN,EDGE_POINTS
        from .test_personal import calibration_groups
        w = self.window
        w.gf.setChecked(False)
        w.save_profile(dict(model=fit_personal(calibration_groups(False),TRAIN,False),
                            key=w.key(),calibration_s=30))
        before = w.path().read_bytes()
        w.worker = object()
        self.addCleanup(setattr,w,"worker",None)
        w.latest = SimpleNamespace(t=monotonic(),features=features((.5,.5),False))
        w.ai_check.click()
        stage = w.stage
        self.assertEqual(stage.targets,EDGE_POINTS)
        def shifted(xy):
            return features((np.array(xy)-.5)*.8+[.58,.44],False)
        stage.groups = [np.tile(shifted(t),(8,1)) for t in EDGE_POINTS]
        w.completed(stage)
        self.assertTrue(set(stage.targets).isdisjoint(EDGE_POINTS))
        self.assertIn("edge_map",w.profile["model"])
        self.assertEqual(before,w.path().read_bytes())
        self.assertFalse(w.cursor_button.isEnabled())
        from .calibration import predict
        for t in stage.targets:
            np.testing.assert_allclose(predict(w.profile["model"],shifted(t)),t,atol=.04)
        self.app.processEvents()
        stage.repaint()
        stage.since -= stage.grace+.1
        x = shifted(stage.targets[0])
        stage.consume(SimpleNamespace(t=monotonic(),features=x,
            obs=SimpleNamespace(features=tuple(x[:10])),latency=5,cpu=5,ram=20,fps=10))
        self.assertIn("Без уточнения краёв",stage.comparison)
        stage.close()
        w.undo_edges.click()
        self.assertNotIn("edge_map",w.profile["model"])

    def test_bias_fine_tuning_is_regularized_and_keeps_base_immutable(self):
        x = np.eye(10)[:5]
        model = {k:np.zeros(s).tolist() for k,s in transfer.SHAPES.items()}
        model.update(source="MPIIFaceGaze-V1",scale=[1.]*10,w=np.eye(10,16).tolist())
        from .personal import ANCHORS
        adapted = transfer.adapt(model,x,np.array(ANCHORS)+[.1,-.1])
        np.testing.assert_allclose(transfer.predict(model,x[0]),[.5,.5])
        np.testing.assert_allclose(transfer.predict(adapted,x[0]),[.55,.45])
