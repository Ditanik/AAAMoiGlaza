import os
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QPoint, QPointF, Qt
from PyQt6.QtTest import QSignalSpy, QTest
from PyQt6.QtWidgets import QApplication, QWidget

import numpy as np

from . import arcade


PROFILE = {"model": {"center": [0., 0.], "weights": [[1., 0.], [0., 1.]],
                     "offset": [0., 0.]}}


class BreakoutTests(unittest.TestCase):
    def test_paddle_bounce_aims_from_impact_offset(self):
        game = arcade.Breakout()
        game.serve()
        game.x, game.y = game.paddle + 50, arcade.PADDLE_Y - arcade.BALL_RADIUS - .2
        game.vx, game.vy = 0., 320.
        game.step(arcade.STEP, game.paddle, True)
        self.assertGreater(game.vx, 0)
        self.assertLess(game.vy, 0)
        self.assertEqual(game.lives, 3)

    def test_brick_side_and_last_brick(self):
        game = arcade.Breakout()
        game.bricks = game.bricks[:1]
        brick, _ = game.bricks[0]
        game.serve()
        game.x, game.y = brick.right() + arcade.BALL_RADIUS + .2, brick.center().y()
        game.vx, game.vy = -320., 25.
        game.step(arcade.STEP, game.paddle, True)
        self.assertGreater(game.vx, 0)
        self.assertEqual((game.state, game.score, game.bricks), ("won", 100, []))

    def test_wall_miss_and_game_over(self):
        game = arcade.Breakout()
        game.serve()
        game.x, game.y = arcade.LEFT + arcade.BALL_RADIUS + .2, 400.
        game.vx, game.vy = -320., 30.
        game.step(arcade.STEP, game.paddle, True)
        self.assertGreater(game.vx, 0)
        for remaining in (2, 1, 0):
            game.serve()
            game.x, game.y = arcade.LEFT + arcade.BALL_RADIUS, arcade.FLOOR + arcade.BALL_RADIUS - .2
            game.vx, game.vy = 0., 320.
            game.step(arcade.STEP, game.paddle, True)
            self.assertEqual(game.lives, remaining)
            self.assertEqual(game.state, "serve" if remaining else "lost")


class ArcadeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.host = QWidget()
        self.host.stage = None
        self.now = 10.
        clock = patch.object(arcade, "monotonic", lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)

    def tearDown(self):
        if self.host.stage is not None:
            self.host.stage.close()
        self.host.close()
        self.app.processEvents()

    def open(self, blocks=False, mouse=False, profile=None, training=False):
        stage = arcade.Arcade(self.host, profile, blocks, mouse)
        stage.training = training
        self.host.stage = stage
        stage.show()
        return stage

    def screen_fraction(self, stage, x, y):
        left, top, scale = stage.viewport()
        point = stage.mapToGlobal(QPointF(left + x * scale, top + y * scale))
        screen = stage.screen().geometry()
        return ((point.x() - screen.x()) / screen.width(),
                (point.y() - screen.y()) / screen.height())

    def test_follow_bounces_and_duplicate_timestamps_do_not_advance(self):
        stage = self.open()
        stage.x, stage.vx = arcade.RIGHT - arcade.FOLLOW_RADIUS - .2, 250.
        self.now += .016
        stage.tick(self.now)
        point = (stage.x, stage.y)
        stage.tick(self.now)
        self.assertLess(stage.vx, 0)
        self.assertEqual((stage.x, stage.y), point)
        QTest.keyClick(stage, Qt.Key.Key_P)
        self.now += .1
        stage.tick(self.now)
        self.assertEqual((stage.x, stage.y), point)
        QTest.keyClick(stage, Qt.Key.Key_Space)
        self.now += .1
        stage.tick(self.now)
        self.assertLess(stage.x, point[0])

    def test_tracking_compares_to_rendered_capture_position_and_ignores_duplicates(self):
        stage = self.open(profile=PROFILE)
        self.now += .01
        stage.grab()  # Runs the normal paint path even with the offscreen Qt platform.
        gaze = self.screen_fraction(stage, stage.x, stage.y)
        sample = SimpleNamespace(t=self.now + .01, features=gaze)
        self.now += .2
        stage.x += 130
        stage.consume(sample)
        stage.consume(sample)
        self.assertEqual((stage.near, stage.measured), (1, 1))
        self.assertAlmostEqual(stage.distance, 0.)
        stage.grab()
        self.now += .01
        stage.consume(SimpleNamespace(t=self.now, features=gaze))
        self.assertEqual((stage.near, stage.measured), (1, 2))
        self.now += .01
        stage.consume(SimpleNamespace(t=self.now, features=(float("nan"), .5)))
        self.assertIsNone(stage.gaze_x)
        self.assertEqual(stage.measured, 2)

    def test_gaze_loss_freezes_play_and_paddle_until_fresh_prediction(self):
        stage = self.open(blocks=True, profile=PROFILE)
        QTest.keyClick(stage, Qt.Key.Key_Space)
        self.assertEqual(stage.game.state, "serve")
        aim = self.screen_fraction(stage, 700, 300)
        self.now += .01
        stage.consume(SimpleNamespace(t=self.now, features=aim))
        QTest.keyClick(stage, Qt.Key.Key_Space)
        self.now += .06
        stage.tick(self.now)
        self.assertGreater(stage.game.paddle, arcade.WIDTH / 2)
        ball = stage.game.x, stage.game.y, stage.game.paddle
        self.now += .35
        stage.tick(self.now)
        self.assertEqual((stage.game.x, stage.game.y, stage.game.paddle), ball)
        stage.consume(SimpleNamespace(t=self.now - .32, features=aim))
        self.now += .01
        stage.tick(self.now)
        self.assertEqual((stage.game.x, stage.game.y, stage.game.paddle), ball)
        stage.consume(SimpleNamespace(t=self.now, features=aim))
        self.now += .02
        stage.tick(self.now)
        self.assertLess(stage.game.y, ball[1])
        self.now += .005
        stage.consume(SimpleNamespace(t=self.now, features=None))
        self.assertIsNone(stage.gaze_x)

    def test_mouse_serve_restart_and_escape_without_profile(self):
        stage = self.open(blocks=True, mouse=True)
        QTest.mouseClick(stage, Qt.MouseButton.LeftButton, pos=QPoint(680, 440))
        self.assertEqual(stage.game.state, "play")
        self.assertGreater(stage.game.paddle, arcade.WIDTH / 2)
        stage.game.score, stage.game.lives = 900, 1
        QTest.keyClick(stage, Qt.Key.Key_R)
        self.assertEqual((stage.game.score, stage.game.lives, len(stage.game.bricks)), (0, 3, 45))
        self.assertTrue(stage.timer.isActive())
        QTest.keyClick(stage, Qt.Key.Key_Escape)
        self.assertIsNone(self.host.stage)
        self.assertFalse(stage.timer.isActive())

    def test_mouse_follow_stops_counting_when_cursor_leaves(self):
        from PyQt6.QtCore import QEvent, QPointF
        stage = self.open(blocks=False,mouse=True)
        stage.mouseMoveEvent(SimpleNamespace(position=lambda:QPointF(320,270)))
        stage.restart()
        stage.follow_step()
        self.assertEqual(stage.measured,1)
        stage.leaveEvent(QEvent(QEvent.Type.Leave))
        stage.follow_step()
        self.assertEqual(stage.measured,1)

    def test_qtimer_advances_even_without_lab_poll(self):
        with patch.object(arcade, "monotonic", monotonic):
            stage = self.open()
            x = stage.x
            self.assertTrue(QSignalSpy(stage.timer.timeout).wait(1000))
            self.assertGreater(stage.x, x)

    def test_breakout_escape_reports_active_time_and_stats(self):
        results = []
        self.host.game_result = results.append
        stage = self.open(blocks=True, mouse=True)
        stage.serve()
        stage.game.vx = stage.game.vy = 0.
        for _ in range(21):
            self.now += .05
            stage.tick(self.now)
        for _ in range(10):
            self.now += .05
            stage.tick(self.now)
        played = stage.active_time
        self.assertGreater(played, 1.)
        QTest.keyClick(stage, Qt.Key.Key_P)
        for _ in range(10):
            self.now += .05
            stage.tick(self.now)
        self.assertEqual(stage.active_time, played)
        QTest.keyClick(stage, Qt.Key.Key_P)
        for _ in range(21):
            self.now += .05
            stage.tick(self.now)
        self.assertGreater(stage.active_time, 2.)
        stage.game.score, stage.game.lives = 300, 2
        del stage.game.bricks[:2]
        QTest.keyClick(stage, Qt.Key.Key_Escape)
        self.assertEqual(len(results), 1)
        text = results[0]
        self.assertIn("Разбивалка блоков — Выход", text)
        self.assertIn("Время активной игры: 0:02", text)
        self.assertIn("Счёт: 300", text)
        self.assertIn("Блоки: разбито 2 из 45", text)
        self.assertIn("Жизни: 2 из 3 (потеряно 1)", text)
        self.assertIn("Потери взгляда:", text)
        self.assertIn("Что даёт упражнение:", text)
        self.assertIn("Рекомендация:", text)

    def test_breakout_win_reports_once_and_close_does_not_repeat(self):
        results = []
        self.host.game_result = results.append
        stage = self.open(blocks=True, mouse=True)
        stage.serve()
        game = stage.game
        game.bricks = game.bricks[-1:]
        brick, _ = game.bricks[0]
        game.x, game.y = brick.right() + arcade.BALL_RADIUS + .2, brick.center().y()
        game.vx, game.vy = -320., 25.
        self.now += .01
        stage.tick(self.now)
        self.assertEqual(game.state, "won")
        self.assertEqual(len(results), 1)
        self.assertIn("Победа", results[0])
        self.assertIn("Блоки: разбито 45 из 45", results[0])
        stage.close()
        self.assertEqual(len(results), 1)

    def test_breakout_loss_reports_defeat(self):
        results = []
        self.host.game_result = results.append
        stage = self.open(blocks=True, mouse=True)
        stage.serve()
        game = stage.game
        game.lives = 1
        game.x = arcade.WIDTH / 2
        game.y = arcade.FLOOR + arcade.BALL_RADIUS - .2
        game.vx, game.vy = 0., 320.
        self.now += .05
        stage.tick(self.now)
        self.assertEqual(game.state, "lost")
        self.assertEqual(len(results), 1)
        self.assertIn("Поражение", results[0])
        self.assertIn("Жизни: 0", results[0])
        self.assertIn("Рекомендация:", results[0])

    def test_breakout_lost_gaze_does_not_add_active_time(self):
        stage = self.open(blocks=True, profile=PROFILE)
        aim = self.screen_fraction(stage, 700, 300)
        self.now += .01
        stage.consume(SimpleNamespace(t=self.now, features=aim))
        QTest.keyClick(stage, Qt.Key.Key_Space)
        for _ in range(10):
            self.now += .04
            stage.consume(SimpleNamespace(t=self.now, features=aim))
            stage.tick(self.now)
        active = stage.active_time
        self.assertGreater(active, .3)
        ball = stage.game.x, stage.game.y
        self.now += .5
        stage.tick(self.now)
        self.assertEqual(stage.active_time, active)
        self.assertEqual((stage.game.x, stage.game.y), ball)
        self.assertEqual(stage.losses, 1)

    def test_follow_escape_reports_tracking_error_and_losses(self):
        results = []
        self.host.game_result = results.append
        stage = self.open(profile=PROFILE)
        self.now += .01
        stage.grab()
        gaze = self.screen_fraction(stage, stage.x, stage.y)
        self.now += .2
        stage.consume(SimpleNamespace(t=self.now - .19, features=gaze))
        stage.consume(SimpleNamespace(t=self.now - .19, features=gaze))
        self.assertEqual((stage.near, stage.measured), (1, 1))
        self.assertAlmostEqual(stage.error_sum, 0., places=3)
        self.now += .35
        stage.tick(self.now)
        self.assertEqual(stage.losses, 1)
        self.now += .01
        stage.consume(SimpleNamespace(t=self.now, features=gaze))
        self.now += .35
        stage.tick(self.now)
        self.assertEqual(stage.losses, 2)
        QTest.keyClick(stage, Qt.Key.Key_Escape)
        self.assertEqual(len(results), 1)
        text = results[0]
        self.assertIn("Сопровождение шарика — Выход", text)
        self.assertIn("Время активной игры:", text)
        self.assertIn("Сопровождение: 100% (1 из 1)", text)
        self.assertIn("Ошибка: 0.0 px", text)
        self.assertIn("Потери взгляда: 2", text)
        self.assertIn("Что даёт упражнение:", text)
        self.assertIn("Рекомендация:", text)

    def test_training_follow_uses_delayed_painted_ball_and_reviews_once(self):
        reviewed = []

        def review(samples):
            reviewed.append((self.host.stage, samples))

        self.host.review_game = review
        stage = self.open(profile=PROFILE, training=True)
        stage.x, stage.y = 200., 250.
        stage.grab()
        self.now = 10.16
        stage.x, stage.y = 620., 410.
        stage.grab()
        features = np.array([.4, .6])
        self.now = 10.31
        stage.consume(SimpleNamespace(t=self.now, features=features))
        features[:] = 0.
        self.assertEqual(len(stage.training_samples), 1)
        stored, target = stage.training_samples[0]
        self.assertIsInstance(stored, np.ndarray)
        np.testing.assert_allclose(stored, [.4, .6])
        expected = self.screen_fraction(stage, 620., 410.)
        self.assertAlmostEqual(target[0], expected[0], places=6)
        self.assertAlmostEqual(target[1], expected[1], places=6)
        QTest.keyClick(stage, Qt.Key.Key_Escape)
        self.assertEqual(len(reviewed), 1)
        self.assertIsNone(reviewed[0][0])
        self.assertIs(reviewed[0][1], stage.training_samples)
        stage.close()
        self.assertEqual(len(reviewed), 1)

    def test_training_excludes_losses_pauses_stale_reset_and_caps(self):
        stage = self.open(profile=PROFILE, training=True)
        self.now = 20.
        stage.grab()
        self.now = 20.15
        stage.consume(SimpleNamespace(t=self.now, features=(.5, .5)))
        self.assertEqual(len(stage.training_samples), 1)
        QTest.keyClick(stage, Qt.Key.Key_P)
        stage.consume(SimpleNamespace(t=self.now, features=(.5, .5)))
        QTest.keyClick(stage, Qt.Key.Key_P)
        self.assertEqual(len(stage.training_samples), 1)
        self.now = 20.5
        stage.grab()
        stage.consume(SimpleNamespace(t=20.19, features=(.5, .5)))
        self.assertEqual(len(stage.training_samples), 1)
        stage.consume(SimpleNamespace(t=self.now, features=None))
        self.assertEqual(len(stage.training_samples), 1)
        stage.restart()
        self.now = 20.85
        stage.consume(SimpleNamespace(t=self.now, features=(.5, .5)))
        self.assertEqual(len(stage.training_samples), 0)
        stage.ball_frames.clear()
        for i in range(arcade.TRAINING_LIMIT + 25):
            t = 1000. + i * .001
            stage.ball_frames.append((t - arcade.TRAINING_DELAY, 100. + i, 200., True, stage.epoch))
            stage.collect_training(SimpleNamespace(t=t, features=np.array([i, i + 1.])))
        self.assertEqual(len(stage.training_samples), arcade.TRAINING_LIMIT)
        np.testing.assert_allclose(stage.training_samples[0][0], [25., 26.])

    def test_training_blocks_autoserves_autopaddles_and_skips_serve_frames(self):
        stage = self.open(blocks=True, profile=PROFILE, training=True)
        self.now = 30.01
        aim = self.screen_fraction(stage, 700, 300)
        stage.consume(SimpleNamespace(t=self.now, features=aim))
        self.now = 30.02
        stage.grab()
        self.assertEqual(stage.game.state, "serve")
        self.now = 30.17
        stage.consume(SimpleNamespace(t=self.now, features=aim))
        self.assertEqual(stage.training_samples, [])
        stage.game.x = 700.
        self.now = 30.18
        stage.tick(self.now)
        self.assertEqual(stage.game.state, "play")
        self.assertGreater(stage.game.paddle, arcade.WIDTH / 2)
        self.now = 30.26
        stage.grab()
        ball = (stage.game.x, stage.game.y)
        self.now = 30.41
        stage.consume(SimpleNamespace(t=self.now, features=(.3, .7)))
        self.assertEqual(len(stage.training_samples), 1)
        stored, target = stage.training_samples[0]
        np.testing.assert_allclose(stored, [.3, .7])
        np.testing.assert_allclose(target, self.screen_fraction(stage, *ball), atol=1e-9)

    def test_training_label_mentions_training_and_escape(self):
        stage = self.open(profile=PROFILE, training=True)
        texts = []
        original = arcade.Arcade.label

        def capture(p, rect, text, *args, **kwargs):
            texts.append(text)
            return original(p, rect, text, *args, **kwargs)

        with patch.object(arcade.Arcade, "label", staticmethod(capture)):
            stage.grab()
        self.assertTrue(any("обучени" in t.lower() and "esc" in t.lower() for t in texts))
