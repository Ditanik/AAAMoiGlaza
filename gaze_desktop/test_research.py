import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from .benchmark import PHRASES
from .research import ResearchPanel, TrialEntry


def report(**changes):
    base = {
        "method": "direct", "dwell_ms": 650, "phrase": PHRASES[0],
        "cohort": "profile-local", "model_label": "Ridge", "camera_fps": 15.0,
        "input_sources": ["gaze"], "seconds": 32, "wpm_5_chars": 8.6,
        "cer": .09, "corrections": 3, "letter_action_hit_rate": .88,
    }
    return base | changes


class ResearchPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.panel = ResearchPanel()

    def tearDown(self):
        self.panel.close()
        self.panel.deleteLater()

    def test_settings_and_trial_buttons_reach_parent_with_the_same_phrase(self):
        methods, delays, practice, trials, comparisons = [], [], [], [], []
        self.panel.method_changed.connect(methods.append)
        self.panel.dwell_changed.connect(delays.append)
        self.panel.try_requested.connect(lambda *args: practice.append(args))
        self.panel.trial_requested.connect(lambda *args: trials.append(args))
        self.panel.compare_requested.connect(lambda: comparisons.append(True))
        self.panel.try_button.click()
        self.assertEqual(practice, [])
        self.panel.set_availability(True, True)
        self.panel.set_active("direct", 700, "Ridge")
        self.assertEqual((methods, delays), ([], []))
        self.panel.method.setCurrentIndex(self.panel.method.findData("grouped"))
        self.panel.dwell.setValue(850)
        self.panel.phrase.setCurrentIndex(1)
        self.panel.try_button.click()
        self.panel.trial_button.click()
        self.panel.method.setCurrentIndex(self.panel.method.findData("gesture"))
        self.panel.trial_button.click()
        self.panel.compare_button.click()
        self.assertEqual(methods, ["grouped", "gesture"])
        self.assertEqual(delays, [850])
        self.assertEqual(practice, [("grouped", 850)])
        self.assertEqual(trials, [("grouped", PHRASES[1], 850), ("gesture", PHRASES[1], 850)])
        self.assertEqual(comparisons, [True])

    def test_comparison_rejects_mixed_input_and_changed_conditions(self):
        first = TrialEntry.from_report(report())
        second = TrialEntry.from_report(report(method="gesture", camera_fps=14))
        self.assertTrue(second.comparable_to(first))
        for changes in (
            {"input_sources": ["gaze", "physical_keyboard"]},
            {"input_sources": ["gaze", "invalid"]},
            {"cohort": ""},
            {"cohort": "profile-next"},
            {"camera_fps": 7.5},
            {"phrase": PHRASES[1]},
            {"dwell_ms": 800},
        ):
            with self.subTest(changes=changes):
                entry = TrialEntry.from_report(report(method="gesture", **changes))
                self.assertFalse(entry.comparable_to(first))

    def test_results_filter_phrases_and_show_mixed_separately(self):
        self.panel.record_trial(report())
        self.panel.record_trial(report(method="gesture"))
        self.assertEqual(self.panel.trial_table.rowCount(), 2)
        self.assertIn("сопоставимые прогоны", self.panel.trial_summary.text())
        self.panel.record_trial(report(method="direct", phrase=PHRASES[1], input_sources=["gaze", "physical_keyboard"]))
        self.assertEqual(self.panel.trial_table.rowCount(), 1)
        self.assertEqual(self.panel.trial_table.item(0, 6).text(), "Смешанный")
        self.panel.trial_phrase.setCurrentIndex(0)
        self.assertEqual(self.panel.trial_table.rowCount(), 2)

    def test_camera_and_synthetic_results_stay_separate(self):
        metrics = {"mean_px": 32, "median_px": 31, "errors_px": [20, 40], "hit_rate": .7, "count": 2}
        self.panel.record_comparison({"source": "synthetic", "algorithms": {"ridge": {"all": metrics}}})
        self.assertIn("Искусственные", self.panel.comparison_summary.text())
        self.assertEqual(self.panel.comparison_table.item(0, 4).text(), "38.0")
        self.panel.record_comparison({"source": "camera", "coverage": {"normal": 3}, "expected_per_pose": 6})
        self.assertIn("3/6", self.panel.comparison_summary.text())
        self.assertEqual(self.panel.comparison_table.rowCount(), 0)
        self.panel.record_comparison({"source": "camera", "moving": True,
                                      "coverage": {"normal": 10}, "expected_per_pose": 12})
        self.assertIn("Движущаяся цель", self.panel.comparison_summary.text())
        self.assertIn("10/12", self.panel.comparison_summary.text())
        self.panel.comparison_source.setCurrentIndex(self.panel.comparison_source.findData("camera"))
        self.assertIn("3/6", self.panel.comparison_summary.text())
        self.panel.comparison_source.setCurrentIndex(self.panel.comparison_source.findData("synthetic"))
        self.assertEqual(self.panel.comparison_table.rowCount(), 1)

    def test_repeatability_requires_multiple_sessions_in_the_same_conditions(self):
        fixed = {"profile_revision": "a", "algorithm": "ridge", "camera_fps": 15,
                 "coverage": {"normal": 6, "head_shift": 6},
                 "normal": {"median_px": 30}, "head_shift": {"median_px": 50}}
        earlier = fixed | {"session": "first"}
        later = fixed | {"session": "second", "normal": {"median_px": 42}}
        self.panel.set_accuracy_history([earlier, earlier | {"normal": {"median_px": 34}}])
        self.assertNotIn("в 2 сессиях", self.panel.repeatability_summary.text())
        self.panel.set_accuracy_history([earlier, later])
        self.assertIn("в 2 сессиях", self.panel.repeatability_summary.text())
        self.assertIn("36 px", self.panel.repeatability_summary.text())
        moved = later | {"moving": True}
        self.panel.set_accuracy_history([earlier, moved])
        self.assertNotIn("в 2 сессиях", self.panel.repeatability_summary.text())

    def test_tracker_controls_and_fixture_graphs(self):
        events = []
        self.panel.algorithm_changed.connect(events.append)
        self.panel.calibration_requested.connect(lambda: events.append("calibration"))
        self.panel.live_point_requested.connect(lambda: events.append("point"))
        self.panel.accuracy_requested.connect(lambda: events.append("accuracy"))
        self.panel.set_gaze_active("pose")
        self.assertEqual(events, [])
        self.panel.set_gaze_availability(can_calibrate=True, can_show_live=True, can_check=True)
        self.panel.mapper.setCurrentIndex(self.panel.mapper.findData("linear"))
        self.panel.calibration_button.click()
        self.panel.live_point_button.click()
        self.panel.compare_button.click()
        self.assertEqual(events, ["linear", "calibration", "point", "accuracy"])
        stats = {"median_px": 22, "errors_px": [22], "targets_xy": [[.5, .5]],
                 "predicted_xy": [[.51, .5]], "rmse_px": 22, "jitter_px": 4}
        self.panel.record_comparison({"source": "fixture",
                                      "algorithms": {"linear": {"all": stats, "mapper_ms_p95": .21}}})
        self.assertEqual(self.panel.comparison_source.currentData(), "fixture")
        self.assertEqual(self.panel.comparison_table.item(0, 7).text(), "22.0")
        self.panel.plot.resize(480, 200)
        for mode in ("errors", "map", "speed"):
            self.panel.plot_mode.setCurrentIndex(self.panel.plot_mode.findData(mode))
            self.assertEqual(self.panel.plot.stats, stats)
            self.assertFalse(self.panel.plot.grab().isNull())
