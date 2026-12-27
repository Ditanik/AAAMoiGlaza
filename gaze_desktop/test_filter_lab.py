import unittest

import numpy as np

from .filter_lab import FILTERS, FPS, compare, create_filter, filter_sequence, sequence


class FilterLabTests(unittest.TestCase):
    def test_filters_reset_before_a_new_tracking_segment(self):
        for name in FILTERS:
            with self.subTest(name=name):
                smoother = create_filter(name)
                self.assertEqual(tuple(smoother.update(300., 200., .03)), (300., 200.))
                smoother.update(320., 210., .03)
                smoother.reset()
                self.assertEqual(tuple(smoother.update(100., 500., .13)), (100., 500.))

    def test_timed_ema_matches_equal_elapsed_time_at_different_fps(self):
        result = []
        for fps in FPS:
            with self.subTest(fps=fps):
                ema = create_filter("ema")
                ema.update(0., 0., 0.)
                for _ in range(round(.8 * fps)):
                    x, _ = ema.update(100., 0., 1 / fps)
                result.append(x)
        self.assertAlmostEqual(*result, places=10)

    def test_guard_drops_an_isolated_outlier_and_accepts_a_coherent_step(self):
        for fps in FPS:
            with self.subTest(fps=fps):
                guarded = create_filter("guarded_euro")
                dt = 1 / fps
                self.assertEqual(guarded.update(0., 0., dt), (0., 0.))
                self.assertEqual(guarded.update(140., -200., dt), (0., 0.))
                self.assertEqual(guarded.update(0., 0., dt), (0., 0.))
                self.assertEqual(guarded.update(400., 0., dt), (0., 0.))
                self.assertGreater(guarded.update(398., 2., dt)[0], 0.)
                self.assertIsNone(guarded.pending)

    def test_sequences_use_paired_noise_and_equal_physical_impulse_counts(self):
        for fps in FPS:
            with self.subTest(fps=fps):
                clean = sequence(fps, impulses=False)
                noisy = sequence(fps)
                np.testing.assert_array_equal(clean.truth, noisy.truth)
                self.assertEqual(tuple(np.unique(clean.phase)), (0, 1, 2, 3, 4))
                self.assertEqual(np.count_nonzero(np.any(clean.observed != noisy.observed, axis=1)), 10)
                np.testing.assert_array_equal(noisy.observed, sequence(fps).observed)
                for name in FILTERS:
                    estimates = filter_sequence(noisy, name)
                    self.assertEqual(estimates.shape, noisy.truth.shape)
                    self.assertTrue(np.all(np.isfinite(estimates)))

    def test_benchmark_separates_lag_error_jitter_and_impulse_response(self):
        report = compare(repeats=3)
        self.assertEqual(report["source"], "synthetic")
        for fps in FPS:
            with self.subTest(fps=fps):
                paired = {row["filter"]: row for row in report["results"] if row["fps"] == fps and row["impulses"]}
                self.assertEqual(set(paired), set(FILTERS))
                guarded = paired["guarded_euro"]
                euro = paired["one_euro"]
                self.assertGreater(guarded["fixation_rmse_px"], guarded["fixation_jitter_px"])
                self.assertLess(guarded["jump_p99_px"], euro["jump_p99_px"])
                self.assertLess(guarded["fixation_jitter_px"], euro["fixation_jitter_px"])
                self.assertGreater(guarded["settling_p50_ms"], euro["settling_p50_ms"])
                self.assertEqual(guarded["settled"], 12)


if __name__ == "__main__":
    unittest.main()
