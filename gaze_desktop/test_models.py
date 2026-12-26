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


def run(calibration, feature_fn=features, seed=84, fps=30):
    rng = np.random.default_rng(seed)
    for frame in range(6000):
        if calibration.target is None:
            break
        measurement = feature_fn(calibration.target) + rng.normal(0., .0006, 10)
        calibration.consume(measurement, .93, 10. + frame / fps)
    return calibration


class ModelTests(unittest.TestCase):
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

    def test_failed_checks_are_not_training_points(self):
        cal = run(Calibration(SCREEN), lambda target: features((.50, .50)))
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
            if slow.target is None:
                break
            row = features(slow.target)
            if frame % 16 == 7:
                row[1] += .15
            if frame % 16 == 12:
                slow.consume(None, 0., 10. + frame / 8.)
            else:
                slow.consume(row, .90, 10. + frame / 8.)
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
