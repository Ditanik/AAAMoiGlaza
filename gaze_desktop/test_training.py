import os
from types import SimpleNamespace
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from .models import Point, fit
from .training import AccuracyRun, Exercise, GAMES


class Clock:
    now = 10.

    def __call__(self):
        return self.now


def features(xy):
    x, y = xy
    return np.array([.50 + .20*x, .43 + .12*y, .51 + .19*x, .42 + .13*y, 0., 0., 0., .52, .45, .27])


class ExerciseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.clock = Clock()
        self.widgets = []

    def tearDown(self):
        for game in self.widgets:
            game.timer.stop()
            game.close()

    def game(self, mode):
        game = Exercise(mode, clock=self.clock, seed=13)
        game.resize(1000, 700)
        game.timer.stop()
        self.widgets.append(game)
        return game

    def frames(self, game, position, count, *, step=.05, **metadata):
        for _ in range(count):
            self.clock.now += step
            xy = position() if callable(position) else position
            px = (xy[0] * game.width(), xy[1] * game.height()) if xy is not None else None
            game.observe(px, self.clock.now, **metadata)
            game.step()

    def test_firefly_requires_fresh_continuous_fixation_and_covers_the_field(self):
        game = self.game("firefly")
        for _ in range(12):
            game.step()
        self.assertEqual(game.score, 0)
        original = game.target
        self.frames(game, original, 7)
        self.frames(game, original, 4, eyes_closed=True)
        self.assertEqual(game.score, 0)
        self.frames(game, original, 7)
        self.clock.now += .40
        game.step()
        self.frames(game, original, 4)
        self.assertEqual(game.score, 0)
        self.frames(game, original, 7)
        self.assertEqual(game.score, 1)
        self.assertNotEqual(game.target, original)
        locations = {original, game.target}
        for _ in range(7):
            self.frames(game, game.target, 12)
            locations.add(game.target)
        self.assertEqual(game.score, 8)
        self.assertGreater(len({round(x * 2) for x, _ in locations}), 2)
        self.assertGreater(len({round(y * 3) for _, y in locations}), 1)

    def test_comet_pauses_trajectory_and_scoring_on_signal_loss(self):
        game = self.game("comet")
        game.target = game.comet_at(0.)
        self.frames(game, lambda: game.target, 16)
        self.assertGreater(game.score, 0)
        target, score, elapsed = game.target, game.score, game.elapsed
        self.frames(game, None, 18)
        self.assertEqual((game.target, game.score, game.elapsed), (target, score, elapsed))
        self.frames(game, lambda: game.target, 13)
        self.assertNotEqual(game.target, target)

    def test_shark_requires_fresh_dwell_for_penalty(self):
        game = self.game("water")
        game.target = (.16, .28)
        self.frames(game, game.target, 11)
        self.assertEqual(game.score, 1)
        self.frames(game, lambda: game.shark_position, 4)
        self.frames(game, lambda: game.shark_position, 6, eyes_closed=True)
        self.assertEqual(game.misses, 0)
        self.frames(game, lambda: game.shark_position, 10)
        self.assertEqual(game.misses, 1)
        self.assertEqual(game.score, 0)
        self.frames(game, lambda: game.shark_position, 10)
        self.assertEqual(game.misses, 1)

    def test_arkanoid_handles_block_paddle_and_loss_without_phantom_collisions(self):
        game = self.game("arkanoid")
        game.blocks = {(3, 0), (0, 0)}
        game.ball, game.velocity = (.50, .366), (0., -.8)
        self.frames(game, (.5, .5), 14, eyes_closed=True)
        self.assertEqual(game.ball, (.50, .366))
        self.assertEqual(game.score, 0)
        self.frames(game, (.5, .5), 5, step=.03)
        self.assertEqual(game.blocks, {(0, 0)})
        self.assertEqual(game.score, 1)
        game.ball, game.velocity = (.5, .82), (0., .6)
        self.frames(game, (.5, .5), 5, step=.03)
        self.assertLess(game.velocity[1], 0.)
        game.ball, game.velocity = (.20, .92), (0., .6)
        self.frames(game, (.5, .5), 4, step=.03)
        self.assertEqual(game.misses, 1)

    def test_guess_scores_correct_choice_and_requires_release_after_wrong_choice(self):
        game = self.game("guess")
        wrong = (game.guess_index + 1) % len(game.letters)
        self.frames(game, game.guess_position(wrong), 17)
        self.assertEqual((game.score, game.misses), (0, 1))
        self.frames(game, game.guess_position(wrong), 20)
        self.assertEqual(game.misses, 1)
        self.frames(game, (.49, .85), 3)
        self.frames(game, game.guess_position(game.guess_index), 12)
        self.assertEqual((game.score, game.misses), (1, 1))

    def test_pause_resume_restart_finish_and_exit(self):
        game = self.game("firefly")
        self.frames(game, game.target, 6)
        elapsed = game.elapsed
        game.toggle_pause()
        self.frames(game, game.target, 20)
        self.assertEqual((game.elapsed, game.score), (elapsed, 0))
        game.toggle_pause()
        self.frames(game, game.target, 7)
        self.assertEqual(game.score, 0)
        self.frames(game, game.target, 5)
        self.assertEqual(game.score, 1)
        game.restart()
        self.assertEqual((game.elapsed, game.score, game.misses), (0., 0, 0))
        results, exits = [], []
        game.finished.connect(results.append)
        game.exit_requested.connect(lambda: exits.append(True))
        self.frames(game, (.50, .90), 712)
        self.assertTrue(game.complete)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["source"], "camera")
        game.request_exit()
        self.assertEqual(len(exits), 1)

    def test_mouse_and_camera_are_separate(self):
        game = self.game("firefly")
        game.use_mouse = True
        position = (game.target[0] * game.width(), game.target[1] * game.height())
        self.frames(game, game.target, 14)
        self.assertEqual(game.score, 0)
        game._mouse_position = position
        for _ in range(12):
            self.clock.now += .05
            game.observe(None, self.clock.now, eyes_closed=True)
            game.step()
        self.assertEqual(game.score, 1)
        self.assertFalse(game.accepted_fixations)

    def test_training_data_need_a_deliberate_confirmation_independent_of_prediction(self):
        for mode in GAMES:
            with self.subTest(mode=mode):
                game = self.game(mode)
                self.frames(game, (.50, .50), 11, features=features((.5, .5)))
                self.assertFalse(game.accepted_fixations)
                game.present_label_target()
                target = game.label_target
                self.frames(game, None, 9, features=features(target))
                self.assertFalse(game.accepted_fixations)
                game.confirm_label_target()
                self.frames(game, None, 9, features=features(target), eyes_closed=True)
                self.assertFalse(game.accepted_fixations)
                self.frames(game, None, 10, step=.08, features=features(target))
                saved, = game.accepted_fixations
                self.assertEqual(saved.xy, target)
                self.assertEqual(saved.pose, "practice")
                self.assertIsNotNone(saved.session)

    def test_all_modes_render_finish_once_restart_and_release_timer(self):
        for mode in GAMES:
            with self.subTest(mode=mode):
                game = self.game(mode)
                game.show()
                self.app.processEvents()
                self.assertFalse(game.grab().isNull())
                game.timer.start()
                results, exits = [], []
                game.finished.connect(results.append)
                game.exit_requested.connect(lambda: exits.append(True))
                self.frames(game, None, 18)
                self.assertEqual(game.elapsed, 0)
                self.frames(game, (.5, .45), 716)
                self.assertFalse(game.grab().isNull())
                self.assertEqual(len(results), 1)
                self.assertGreater(results[0]["valid_seconds"], 0.)
                self.assertEqual(results[0]["source"], "camera")
                self.assertFalse(game.timer.isActive())
                QTest.keyClick(game, Qt.Key.Key_R)
                self.assertTrue(game.timer.isActive())
                self.assertEqual((game.elapsed, game.score, game.misses), (0., 0, 0))
                QTest.keyClick(game, Qt.Key.Key_Escape)
                game.restart()
                self.assertEqual(exits, [True])
                self.assertFalse(game.timer.isActive())

    def test_firefly_difficulty_changes_scoring_area_and_reports_fixation_metrics(self):
        game = self.game("firefly")
        normal_radius = game.target_radius
        game.difficulty_box.setCurrentIndex(2)
        self.assertLess(game.target_radius, normal_radius)
        target = game.target
        self.frames(game, (.03, .4), 8)
        self.frames(game, target, 11)
        self.assertEqual(game.score, 0)
        self.frames(game, target, 4)
        self.assertEqual(game.score, 1)
        self.frames(game, (.03, .4), 715)
        self.assertEqual(game.result["difficulty"], 3)
        self.assertEqual(game.result["median_fixation_spread_px"], 0)
        self.assertGreater(game.result["median_acquisition_ms"], 0)
        self.assertEqual(game.result["success_rate"], .5)

    def test_comet_delay_metric_recovers_known_lag_and_needs_following_signal(self):
        game = self.game("comet")
        for dt in (.04, .025):
            with self.subTest(dt=dt):
                game.restart()
                self.frames(game, lambda: game.comet_at(max(0., game.elapsed + dt - .125)),
                            round(36. / dt), step=dt)
                self.assertLessEqual(abs(game.result["estimated_lag_ms"] - 125), 25)
                self.assertGreater(game.result["turn_seconds"], 0.)
                self.assertIsNotNone(game.result["mean_turn_error_px"])
                self.assertGreater(game.result["motion_deviation_px_per_s"], 0.)
        game.restart()
        self.frames(game, (.5, .55), 712)
        self.assertIsNone(game.result["estimated_lag_ms"])

    def test_guess_can_cancel_with_backspace_and_dwell_is_configurable(self):
        game = self.game("guess")
        game.show()
        self.app.processEvents()
        game.dwell_box.setValue(800)
        correct = game.guess_index
        self.frames(game, game.guess_position(correct), 12)
        self.assertEqual(game.score, 0)
        self.assertGreater(game.hold, 0.)
        QTest.keyClick(game, Qt.Key.Key_Backspace)
        self.assertEqual(game.hold, 0.)
        self.frames(game, game.guess_position(correct), 20)
        self.assertEqual(game.score, 0)
        self.frames(game, (.50, .85), 2)
        self.frames(game, game.guess_position(correct), 18)
        self.assertEqual(game.score, 1)
        self.assertNotEqual(game.guess_index, correct)
        self.frames(game, (.50, .85), 712)
        self.assertEqual(game.result["accuracy"], 1.)
        self.assertEqual(game.result["dwell_ms"], 800)
        self.assertGreater(game.result["correct_choices_per_minute"], 0.)

    def test_gaze_frames_from_before_resume_stale_and_future_frames_never_add_time(self):
        game = self.game("firefly")
        px = game.point(*game.target)
        position = (px.x(), px.y())
        self.frames(game, game.target, 5)
        game.toggle_pause()
        self.clock.now += 1.
        game.toggle_pause()
        elapsed = game.elapsed
        for timestamp in (self.clock.now - .15, self.clock.now - .10, self.clock.now - .05):
            game.observe(position, timestamp)
        self.assertEqual(game.elapsed, elapsed)
        self.assertIsNone(game.gaze)
        self.clock.now += 1.
        game.observe(position, self.clock.now - .50)
        game.observe(position, self.clock.now + 1.)
        self.assertIsNone(game.gaze)
        self.frames(game, game.target, 11)
        self.assertEqual(game.score, 1)

    def test_switching_to_mouse_cancels_pending_label_and_restarts_round(self):
        game = self.game("firefly")
        self.frames(game, game.target, 11)
        self.assertEqual(game.score, 1)
        game.present_label_target()
        game.confirm_label_target()
        target = game.label_target
        self.frames(game, None, 6, step=.08, features=features(target))
        game.use_mouse = True
        self.assertIsNone(game.label_target)
        self.assertFalse(game.label_frames)
        self.assertEqual(game.score, 0)
        game.use_mouse = False
        self.frames(game, None, 20, step=.08, features=features(target))
        self.assertFalse(game.accepted_fixations)


class AccuracyTests(unittest.TestCase):
    size = (1200, 800)

    def setUp(self):
        training = tuple(Point((x, y), features((x, y)), f"tr-{x}-{y}", "train")
                         for x in (.12, .5, .88) for y in (.16, .5, .84))
        verification = (Point((.46, .22), features((.46, .22)), "check-1", "calibration"),)
        self.profile = SimpleNamespace(model=fit(training, "linear"), training=training, verification=verification)

    def observation(self, timestamp, target, *, closed=False):
        return SimpleNamespace(timestamp=timestamp, quality=.92, features=features(target), closed=closed)

    def test_fixed_targets_are_seeded_and_held_out_from_profile(self):
        run = AccuracyRun(self.profile, self.size, 10., seed=21)
        again = AccuracyRun(self.profile, self.size, 10., seed=21)
        self.assertEqual(run.targets, again.targets)
        self.assertNotEqual(run.targets, AccuracyRun(self.profile, self.size, 10., seed=7).targets)
        prior = {*[p.xy for p in self.profile.training], *[p.xy for p in self.profile.verification]}
        self.assertFalse(prior.intersection(run.targets))
        for pose in ("normal", "head_shift"):
            self.assertEqual(run.pose, pose)
            for index in range(run.expected_per_pose):
                start = run.started
                target = run.target
                for frame in range(9):
                    observation = self.observation(start + .70 + .10 * frame, target)
                    run.consume(observation)
                    run.consume(observation)
                run.tick(start + 1.65)
            if run.waiting:
                run.advance_pose(run.started + .2)
        report = run.report()
        self.assertTrue(report["completed"])
        self.assertEqual(report["tracking_task"], "fixed_fixations")
        self.assertEqual(report["coverage"], {"normal": 6, "head_shift": 6})
        self.assertEqual(len(run.points[0].frames), 9)
        self.assertLess(report["active_model"]["normal"]["median_px"], 4.)

    def test_pursuit_uses_capture_time_trajectory_never_a_fixed_last_position(self):
        run = AccuracyRun(self.profile, self.size, 10., moving=True, seed=21)
        for pose in ("normal", "head_shift"):
            self.assertEqual(run.pose, pose)
            started = run.started
            for frame in range(int(run.pursuit_duration * 30)):
                now = started + frame / 30
                run.consume(self.observation(now, run.target_at(now), closed=pose == "head_shift"))
                run.tick(now)
            run.tick(started + run.pursuit_duration + .02)
            if run.waiting:
                run.advance_pose(run.started + run.pursuit_duration + .5)
        report = run.report()
        self.assertEqual(report["tracking_task"], "moving_pursuit")
        self.assertTrue(report["completed"])
        self.assertEqual(report["coverage"]["normal"], run.expected_per_pose)
        self.assertEqual(report["coverage"]["head_shift"], 0)
        self.assertLess(report["active_model"]["normal"]["median_px"], 4.)
        self.assertIsNone(report["active_model"]["normal"]["jitter_px"])
        self.assertEqual(len({point.xy for point in run.points}), run.expected_per_pose)
        self.assertTrue(all(point.session == run.session for point in run.points))
