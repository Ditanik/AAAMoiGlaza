import unittest

import numpy as np

if __package__:
    from .fixfilter import GazeFilter
else:
    from fixfilter import GazeFilter


class GazeFilterTest(unittest.TestCase):
    def test_short_moderate_burst_does_not_snap(self):
        gaze = GazeFilter()
        gaze.update(0, [.5,.5])
        gaze.update(.1, [.56,.5])
        point = gaze.update(.2, [.59,.5])
        self.assertTrue(.52 < point[0] < .55)
        for i in range(3, 15):
            point = gaze.update(i/10, [.59,.5])
        self.assertAlmostEqual(point[0], .59, places=2)

    def test_synthetic_fixation_reduces_rms_noise_across_frame_rates(self):
        center = np.array([0.45, 0.55])
        noise = np.random.default_rng(42).normal(0, 0.012, (300, 2))
        samples = center + noise
        for fps in (7.5, 15, 30):
            with self.subTest(fps=fps):
                gaze = GazeFilter()
                filtered = np.array([
                    gaze.update(i / fps, sample) for i, sample in enumerate(samples)
                ])
                raw_rms = np.sqrt(np.mean(noise[30:] ** 2))
                filtered_rms = np.sqrt(np.mean((filtered[30:] - center) ** 2))
                self.assertLess(filtered_rms, 0.65 * raw_rms)

    def test_step_and_isolated_outlier_across_frame_rates(self):
        start = np.array([0.2, 0.3])
        end = np.array([0.71, 0.79])
        step_first = end + np.array([-0.015, 0.008])
        for fps in (7.5, 15, 30):
            with self.subTest(fps=fps):
                gaze = GazeFilter()
                np.testing.assert_array_equal(gaze.update(0, start), start)
                np.testing.assert_array_equal(gaze.update(1 / fps, end), start)
                np.testing.assert_array_equal(gaze.update(2 / fps, start), start)
                np.testing.assert_array_equal(gaze.update(3 / fps, step_first), start)
                np.testing.assert_array_equal(gaze.update(4 / fps, end), end)
                np.testing.assert_array_equal(gaze.update(5 / fps, end), end)

    def test_unrelated_jumps_do_not_confirm_each_other(self):
        gaze = GazeFilter()
        center = np.array([0.5, 0.5])
        left = np.array([0.2, 0.5])
        right = np.array([0.8, 0.5])
        gaze.update(0, center)
        np.testing.assert_array_equal(gaze.update(0.1, left), center)
        np.testing.assert_array_equal(gaze.update(0.2, right), center)
        np.testing.assert_array_equal(gaze.update(0.3, right), right)

    def test_small_shift_has_consistent_response_in_elapsed_time(self):
        start = np.array([0.45, 0.55])
        end = start + np.array([0.025, -0.02])
        outputs = []
        for intervals in ((0.1, 0.1, 0.1), (0.04, 0.06, 0.12, 0.08)):
            gaze = GazeFilter()
            gaze.update(0, start)
            for t in np.cumsum(intervals):
                result = gaze.update(t, end)
            outputs.append(result)
        np.testing.assert_allclose(outputs[0], outputs[1], rtol=0, atol=1e-12)
        self.assertGreater(np.linalg.norm(outputs[0] - start), 0.015)
        self.assertGreater(np.linalg.norm(outputs[0] - end), 0.001)

    def test_losses_break_confirmation_and_long_gaps_reseed(self):
        start = np.array([0.2, 0.3])
        end = np.array([0.8, 0.9])
        for lost in (None, np.array([np.nan, 0.5]), np.array([[0.5, 0.5]])):
            with self.subTest(lost=lost):
                gaze = GazeFilter()
                self.assertIsNone(gaze.update(0, lost))
                gaze.update(0.1, start)
                np.testing.assert_array_equal(gaze.update(0.2, end), start)
                self.assertIsNone(gaze.update(0.25, lost))
                np.testing.assert_array_equal(gaze.update(0.3, end), start)
                self.assertIsNone(gaze.update(0.5, lost))
                self.assertIsNone(gaze.update(0.6, lost))
                np.testing.assert_array_equal(gaze.update(0.7, end), end)
                np.testing.assert_array_equal(gaze.update(1.1, start), start)

    def test_candidate_expires_before_full_reset(self):
        gaze = GazeFilter()
        start = np.array([0.2, 0.3])
        end = np.array([0.8, 0.9])
        gaze.update(0, start)
        np.testing.assert_array_equal(gaze.update(0.1, end), start)
        np.testing.assert_array_equal(gaze.update(0.33, end), start)
        np.testing.assert_array_equal(gaze.update(0.43, end), end)

    def test_coordinates_are_unclipped_and_buffers_are_independent(self):
        gaze = GazeFilter()
        start = np.array([-0.2, 1.3])
        end = np.array([1.2, -0.3])
        first = gaze.update(0, start)
        np.testing.assert_array_equal(first, [-0.2, 1.3])
        start[:] = 0
        first[:] = 1
        np.testing.assert_array_equal(gaze.update(0.1, end), [-0.2, 1.3])
        end[:] = 0
        np.testing.assert_array_equal(gaze.update(0.2, np.array([1.2, -0.3])), [1.2, -0.3])

    def test_invalid_times_do_not_change_state(self):
        gaze = GazeFilter()
        start = np.array([0.2, 0.3])
        end = np.array([0.8, 0.9])
        gaze.update(1, start)
        self.assertIsNone(gaze.update(1, end))
        self.assertIsNone(gaze.update(0.9, end))
        self.assertIsNone(gaze.update(float("nan"), end))
        np.testing.assert_array_equal(gaze.update(1.1, end), start)


if __name__ == "__main__":
    unittest.main()
