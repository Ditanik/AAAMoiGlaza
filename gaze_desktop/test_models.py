import tempfile
import unittest

import numpy as np

from .calibration import Calibration
from .models import ALGORITHMS, Point, ProfileStore, evaluate, fit


SCREEN = (1920, 1080)


def features(xy, shift=0.):
    x, y = xy
    h = .46 + .25 * (x - .5 + shift)
    v = .48 + .16 * (y - .5)
    return np.array([h, v, h + .025, v - .019, 0., 0., 0., .52, .45, .27])


def run(calibration, feature_fn=features, seed=84, fps=30, start=10.):
    rng = np.random.default_rng(seed)
    for frame in range(6000):
        now = start + frame / fps
        if calibration.paused:
            calibration.tick(now)
            continue
        if calibration.target is None:
            break
        measurement = feature_fn(calibration.target) + rng.normal(0., .0006, 10)
        calibration.consume(measurement, .93, now)
    return calibration


class ModelTests(unittest.TestCase):
    def test_explicit_retry_keeps_confirmed_anchors_after_camera_loss(self):
        cal = Calibration(SCREEN)
        now = 10.
        while cal.completed < 3:
            cal.consume(features(cal.target), .94, now)
            now += 1. / 30.
        next_target = cal.target
        cal.tick(now + 9.)
        self.assertEqual(cal.status, "failed")
        self.assertEqual(cal.report["failure_reason"], "no_frames")
        self.assertTrue(cal.can_retry)
        self.assertTrue(cal.retry(now + 10.))
        self.assertEqual(cal.target, next_target)
        self.assertEqual(cal.completed, 3)
        run(cal, start=now + 10.01)
        self.assertEqual(cal.status, "passed")
        self.assertEqual(len(cal.training), 12)
        self.assertFalse({p.xy for p in cal.training} & {p.xy for p in cal.verification})

    def test_game_calibrations_use_nine_anchors_then_independent_checks(self):
        regular = run(Calibration(SCREEN))
        for game in ("firefly", "comet"):
            with self.subTest(game=game):
                guided = run(Calibration.for_game(SCREEN, "ridge", game), fps=30)
                self.assertEqual(guided.status, "passed")
                self.assertEqual(guided.report["game"], game)
                self.assertEqual((len(guided.training), len(guided.verification)), (9, 5))
                self.assertFalse({p.xy for p in guided.training} & {p.xy for p in guided.verification})
                self.assertIn("repeat_center_error_px", guided.report)
                self.assertLess(guided.elapsed_seconds, regular.elapsed_seconds)

    def test_comparison_has_independent_targets(self):
        cal = run(Calibration(SCREEN))
        self.assertEqual(cal.status, "passed")
        self.assertGreaterEqual(cal.elapsed_seconds, 15)
        self.assertLessEqual(cal.elapsed_seconds, 30)
        self.assertFalse({p.xy for p in cal.training} & {p.xy for p in cal.verification})
        self.assertIn("repeat_center_error_px", cal.report)
        for algorithm in ALGORITHMS:
            model = fit(cal.training, algorithm)
            report = evaluate(model, cal.verification, SCREEN)
            self.assertEqual(report["count"], len(cal.verification))
            self.assertEqual(len(report["errors_px"]), len(cal.verification))
            self.assertGreater(report["jitter_px"], 0.)
            self.assertLess(report["mean_px"], 250.)
        source = features((.40, .65))
        predicted = cal.model.predict(source, .95)
        self.assertGreater(predicted.confidence, .9)
        displaced = source.copy()
        displaced[4] = 1.2
        self.assertLess(cal.model.predict(displaced, .95).confidence, .2)

    def test_keyboard_calibration_uses_local_quadrants_and_key_radii(self):
        bounds = (.16, .64, .72, .29)
        keys = (.064, .067)
        baseline = run(Calibration(SCREEN)).to_profile("camera")
        cal = run(Calibration.for_keyboard(SCREEN, "ridge", bounds, baseline, key_size=keys))
        self.assertEqual(cal.status, "passed")
        self.assertEqual((len(cal.training), len(cal.verification)), (9, 5))
        self.assertEqual(cal.report["scope"], "keyboard")
        self.assertIn("repeat_center_error_px", cal.report)
        left, top, width, height = bounds
        for point in cal.training + cal.verification:
            x, y = point.xy
            self.assertTrue(left < x < left + width and top < y < top + height)
        self.assertFalse({p.xy for p in cal.training} & {p.xy for p in cal.verification})
        self.assertLess(cal.report["p95_box_radii"], 1.)
        with tempfile.TemporaryDirectory() as directory:
            store = ProfileStore(directory)
            store.save(cal.to_profile("camera"))
            loaded = store.load("camera", SCREEN)
            self.assertEqual(loaded.keyboard_bounds, bounds)
            self.assertEqual(loaded.keyboard_key_size, keys)
            self.assertIsNone(loaded.reverted().keyboard_bounds)
            with self.assertRaises(ValueError):
                Calibration.drift(SCREEN, loaded)

    def test_keyboard_calibration_rejects_near_misses_on_narrow_keys(self):
        bounds = (.15, .55, .74, .40)
        cal = Calibration.for_keyboard(SCREEN, "ridge", bounds, key_size=(.042, .07))
        cal = run(cal, lambda xy: features(xy, .034 if cal.role == "check" else 0.))
        self.assertEqual(cal.status, "failed")
        self.assertLess(cal.report["mean_normalized"], .065)
        self.assertLess(cal.report["hit_rate"], .80)
        self.assertGreater(cal.report["mean_box_radii"], 1.)
        with self.assertRaises(ValueError):
            Calibration.for_keyboard(SCREEN, "ridge", (.80, .60, .40, .25))

    def test_failed_checks_are_not_training_points(self):
        cal = Calibration(SCREEN)
        cal = run(cal, lambda target: features(target, .09 if cal.role == "check" else 0.))
        self.assertEqual(cal.status, "failed")
        self.assertEqual(len(cal.round_reports), 3)
        self.assertGreater(len(cal.training), 9)
        self.assertFalse({p.xy for p in cal.training} & set(cal._used_check_points))
        with self.assertRaises(ValueError):
            cal.to_profile("unusable")

    def test_slow_camera_can_gather_enough_frames(self):
        slow = run(Calibration(SCREEN), fps=8)
        self.assertEqual(slow.status, "passed")
        self.assertGreater(slow.elapsed_seconds, run(Calibration(SCREEN)).elapsed_seconds)

    def test_slow_camera_recovers_from_an_isolated_bad_observation(self):
        slow = Calibration(SCREEN)
        for frame in range(512):
            now = 10. + frame / 8.
            if slow.paused:
                slow.tick(now)
                continue
            if slow.target is None:
                break
            row = features(slow.target)
            if frame % 16 == 7:
                row[1] += .15
            if frame % 16 == 12:
                slow.consume(None, 0., now)
            else:
                slow.consume(row, .90, now)
        self.assertEqual(slow.status, "passed")

    def test_final_center_repeat_rejects_late_drift(self):
        cal = Calibration(SCREEN)
        cal = run(cal, lambda xy: features(xy, .23 if cal.role == "repeat" else 0.))
        self.assertEqual(cal.status, "failed")
        self.assertEqual(cal.report["failure_reason"], "repeat_center")
        self.assertGreater(cal.report["repeat_center_error_px"], .10 * SCREEN[0])

    def test_guide_adds_pose_observations(self):
        def camera(xy, yaw=0., distance=.27):
            row = features(xy)
            row[[0, 2]] += .24 * yaw + .05 * (distance - .27)
            row[4] = yaw
            row[7] += .16 * yaw
            row[9] = distance
            return row

        movements = {
            (.44, .54): (-.19, .27), (.56, .54): (.19, .27), (.50, .64): (0., .20),
        }
        guided = run(Calibration(SCREEN), lambda xy: camera(xy, *movements.get(xy, ())))
        self.assertEqual(guided.status, "passed")
        self.assertEqual({point.pose for point in guided.training}, {"", "left", "right", "farther"})
        neutral = fit([point for point in guided.training if not point.pose])
        check = [Point(xy, camera(xy, .16)) for xy in ((.33, .34), (.68, .68))]
        self.assertLess(
            evaluate(guided.model, check, SCREEN)["mean_px"],
            .7 * evaluate(neutral, check, SCREEN)["mean_px"],
        )

    def test_invalid_and_blink_frames_cannot_advance(self):
        cal = Calibration(SCREEN)
        for frame in range(300):
            timestamp = 10. + frame / 30
            cal.consume(features(cal.target), .99, timestamp, blink=True)
        self.assertEqual(cal.completed, 0)
        self.assertEqual(cal.progress, 0.)
        cal.tick(20.)
        cal.tick(29.)
        cal.tick(38.)
        self.assertEqual(cal.status, "failed")

    def test_slow_stream_counts_available_eye_frames_across_blinks(self):
        slow = Calibration(SCREEN)
        for frame in range(650):
            now = 10. + frame / 6.
            if slow.paused:
                slow.tick(now)
                continue
            if slow.target is None:
                break
            slow.consume(features(slow.target), .95, now, frame % 5 == 3)
        self.assertEqual(slow.status, "passed")
        capture = slow.report["capture"]
        self.assertGreater(capture["counts"]["blink"], 0)
        self.assertGreater(capture["counts"]["rests"], 0)
        self.assertEqual(capture["phases"], [
            {"round": 1, "phase": "train", "collected": 12, "expected": 12},
            {"round": 1, "phase": "check", "collected": 5, "expected": 5},
            {"round": 1, "phase": "repeat", "collected": 1, "expected": 1},
        ])

    def test_manual_pause_preserves_target_without_timeout(self):
        cal = Calibration(SCREEN)
        cal.tick(10.)
        target = cal.target
        cal.toggle_pause(11.)
        cal.tick(40.)
        self.assertTrue(cal.paused)
        self.assertIsNone(cal.target)
        self.assertEqual(cal.status, "collecting")
        cal.toggle_pause(41.)
        cal.tick(42.)
        self.assertEqual(cal.target, target)
        self.assertEqual(cal.diagnostics["paused_seconds"], 30.)

    def test_capture_blocker_explains_stalled_slow_or_occluded_camera(self):
        frozen = Calibration(SCREEN)
        frozen.tick(10.)
        frozen.tick(19.)
        self.assertEqual(frozen.report["failure_reason"], "no_frames")
        for fps, blink, reason in ((2, False, "low_fps"), (20, False, "face_gaps"),
                                   (20, True, "blink_gaps")):
            cal = Calibration(SCREEN)
            for frame in range(fps * 20):
                cal.consume(None, 0., 10. + frame / fps, blink, fps=fps)
            self.assertEqual(cal.report["failure_reason"], reason)
            self.assertEqual(cal.report["capture"]["observed_fps"], fps)

    def test_explicit_drift_and_rollback_round_trip(self):
        baseline = run(Calibration(SCREEN)).to_profile("camera", "display")
        drift = run(Calibration.drift(SCREEN, baseline), lambda xy: features(xy, .055))
        self.assertEqual(drift.status, "passed")
        self.assertLess(drift.report["mean_px"], drift.report["previous_mean_px"])
        revised = drift.to_profile("camera", "display")
        self.assertIsNotNone(revised.rollback)
        with tempfile.TemporaryDirectory() as directory:
            store = ProfileStore(directory)
            store.save(revised)
            loaded = store.load("camera", SCREEN, "display")
            self.assertIsNone(store.load("other", SCREEN, "display"))
            self.assertIsNone(store.load("camera", SCREEN, "other"))
            row = features((.62, .5))
            np.testing.assert_allclose(loaded.model.predict(row).xy, revised.model.predict(row).xy)
            self.assertEqual(len(loaded.training[0].frames), 1)
            reverted = loaded.reverted()
            np.testing.assert_allclose(reverted.model.predict(row).xy, baseline.model.predict(row).xy)
            path = store.path("camera", SCREEN, "display")
            path.write_text("{", encoding="utf-8")
            self.assertIsNone(store.load("camera", SCREEN, "display"))

    def test_personalization_needs_confirmed_labels_and_can_reject(self):
        baseline = run(Calibration(SCREEN)).to_profile("camera")
        with self.assertRaises(ValueError):
            Calibration.personalize(SCREEN, baseline, baseline.verification)
        samples = [
            Point(xy, features((.95, .95)), str(index), "confirmed-game")
            for index, xy in enumerate(((.30, .30), (.70, .31), (.60, .65), (.34, .70)))
        ]
        cal = run(Calibration.personalize(SCREEN, baseline, samples))
        self.assertEqual(cal.status, "failed")
        self.assertFalse({p.xy for p in cal.training} & {p.xy for p in cal.verification})

    def test_guided_personalization_checks_fresh_targets(self):
        baseline = run(Calibration(SCREEN)).to_profile("camera")
        cal = run(Calibration.personalize(SCREEN, baseline))
        self.assertEqual(cal.status, "failed")  # Stable behavior has no gain to adopt.
        self.assertGreaterEqual(len(cal.training), 4)
        used = {point.xy for point in (*baseline.training, *baseline.verification, *cal.training)}
        self.assertFalse(used & {point.xy for point in cal.verification})
        self.assertIn("previous_mean_px", cal.report)

    def test_local_repair_preserves_distant_regions_and_can_be_reloaded(self):
        baseline = run(Calibration(SCREEN)).to_profile("camera")
        center = (.72, .72)

        def locally_shifted(xy):
            distance = np.linalg.norm(np.subtract(xy, center))
            return features(xy, .07 * np.exp(-distance**2 / .025))

        repair = run(Calibration.repair(SCREEN, baseline, center), locally_shifted)
        self.assertEqual(repair.status, "passed")
        self.assertLess(repair.report["local_mean_px"], .6 * repair.report["previous_local_mean_px"])
        self.assertAlmostEqual(
            repair.report["other_regions_mean_px"], repair.report["previous_other_regions_mean_px"],
        )
        with tempfile.TemporaryDirectory() as directory:
            store = ProfileStore(directory)
            changed = repair.to_profile("camera")
            store.save(changed)
            loaded = store.load("camera", SCREEN)
            sample = locally_shifted(center)
            np.testing.assert_allclose(loaded.model.predict(sample).xy, changed.model.predict(sample).xy)


if __name__ == "__main__":
    unittest.main()
