"""Synthetic personal calibration and paired validation without hardware."""

import json
import os
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from . import personal
from .calibration import CHECK, EXTENDED, predict
from .evidence import paired_reports
from .ocular import FEATURE_COUNT
from .personal import PERSONAL, ROUTE, TRAIN, PersonalEngine, controls, fit_personal


FILTERED = "Мой взгляд · фильтр"
MEDIA_PIPE = "MediaPipe"
OPENVINO = "OpenVINO"
FOLLOWER = "GazeFollower 1"


def features(target, with_gf, head=0.0):
    x, y = np.asarray(target) - 0.5
    geometry = np.array([
        0.22 * x, 0.13 * y, 0.20 * x, 0.15 * y,
        head, -head / 2, 0.01, 0.0, 0.0, 0.24,
    ])
    direction = np.array([0.6 * x, 0.7 * y, 1.0])
    follower = np.tile([0.4 * x, 0.5 * y], 129) if with_gf else []
    eyes = np.tile([0.3 * x, 0.4 * y], FEATURE_COUNT // 2)
    return np.concatenate([geometry, direction, follower, eyes])


def calibration_groups(with_gf):
    rng = np.random.default_rng(42)
    groups = []
    for i, target in enumerate(TRAIN):
        center = features(target, with_gf, head=0.02 * (i % 5 - 2))
        groups.append(center + rng.normal(0, 0.0004, (7 + i % 3, center.size)))
    return groups


class PersonalTests(unittest.TestCase):
    def test_cv_holds_every_repeat_of_an_unseen_location_together(self):
        self.assertEqual(len(TRAIN), 19)
        self.assertEqual(set(TRAIN), set(EXTENDED))
        self.assertEqual(len(CHECK), 9)
        self.assertTrue(set(TRAIN).isdisjoint(CHECK))
        with patch.object(personal, "_fit_view", wraps=personal._fit_view) as fit_view:
            fit_personal(calibration_groups(False), TRAIN, False)

        full = Counter(TRAIN)
        omitted = Counter()
        for call in fit_view.call_args_list:
            labels = Counter(map(tuple, call.args[2]))
            if labels != full:
                held_out = full - labels
                self.assertEqual(len(held_out), 1)
                location, count = held_out.most_common(1)[0]
                self.assertEqual(count, full[location])
                self.assertNotIn(location, labels)
                omitted[location] += 1
        self.assertEqual(set(omitted), set(EXTENDED))
        self.assertEqual(len(set(omitted.values())), 1)

    def test_unseen_targets_and_model_json_in_both_feature_layouts(self):
        for with_gf in (False, True):
            with self.subTest(with_gf=with_gf):
                groups = calibration_groups(with_gf)
                model = fit_personal(groups, TRAIN, with_gf)
                saved = json.loads(json.dumps(model, allow_nan=False))
                self.assertEqual(model, saved)
                expected_dims = {"iris": 2, "direction": 2, "eyes": FEATURE_COUNT, "iris_pose": 8}
                expected_controls = {MEDIA_PIPE: 10, OPENVINO: 3}
                if with_gf:
                    expected_dims.update(mgaze=2, embedding=256)
                    expected_controls[FOLLOWER] = 258
                self.assertEqual({name.split(":")[0] for name in saved["personal"]}, set(expected_dims))
                self.assertEqual(set(saved["controls"]), set(expected_controls))
                for name, expert in saved["personal"].items():
                    dim = expected_dims[name.split(":")[0]]
                    mean, coef, offset = expert["params"]
                    self.assertEqual(np.shape(mean), (dim,))
                    self.assertEqual(np.shape(coef), (dim, 2))
                    self.assertEqual(np.shape(offset), (2,))
                    self.assertEqual(np.shape(expert["weight"]), (2,))
                    self.assertEqual(np.shape(expert["cv_rmse"]), (2,))
                np.testing.assert_allclose(
                    np.sum([expert["weight"] for expert in saved["personal"].values()], axis=0),
                    [1, 1],
                )
                for name, dim in expected_controls.items():
                    self.assertEqual(np.shape(saved["controls"][name]["weights"]), (dim, 2))
                for i, target in enumerate(CHECK):
                    frame = features(target, with_gf, head=0.13 * (-1)**i)
                    xy = predict(saved, frame)
                    self.assertEqual(xy.shape, (2,))
                    np.testing.assert_allclose(xy, predict(model, frame), atol=1e-12)
                    np.testing.assert_allclose(xy, target, atol=0.05, rtol=0)
                    for name, xy_control in controls(saved, frame).items():
                        self.assertEqual(xy_control.shape, (2,), name)
                        self.assertTrue(np.isfinite(xy_control).all(), name)
                self.assertEqual(controls(saved, None), dict.fromkeys(expected_controls))

    def test_unusable_calibration_is_rejected(self):
        groups = calibration_groups(False)
        nonfinite = groups[0].copy()
        nonfinite[0, 0] = np.nan
        for bad_groups, targets in (
            (groups[:-1], TRAIN),
            (groups[:8], TRAIN[:8]),
            ([groups[0][:6], *groups[1:]], TRAIN),
            ([nonfinite, *groups[1:]], TRAIN),
            ([np.tile(groups[0][0], (7, 1))] * len(TRAIN), TRAIN),
        ):
            with self.subTest(groups=len(bad_groups), targets=len(targets)):
                with self.assertRaises(ValueError):
                    fit_personal(bad_groups, targets, False)

    def test_engine_joins_sources_from_one_frame_in_model_order(self):
        frame = np.zeros((2, 3, 3), dtype=np.uint8)
        points = np.zeros((478, 2))
        geometry = np.arange(10)
        direction = np.arange(3) + 10
        follower = np.arange(258) + 13
        eyes = np.arange(FEATURE_COUNT) + 271
        for with_gf in (False, True):
            with (
                self.subTest(with_gf=with_gf),
                patch("gaze_engine_lab.ov.Engine") as ov,
                patch("gaze_engine_lab.gf.Engine") as gf,
                patch("gaze_engine_lab.ocular.extract", return_value=eyes) as extract,
            ):
                ov.return_value.infer.return_value = direction
                gf.return_value.infer.return_value = follower
                engine = PersonalEngine(with_gf)
                try:
                    output = engine.infer(frame, points, geometry)
                    blocks = [geometry, direction, follower, eyes] if with_gf else [geometry, direction, eyes]
                    self.assertEqual(output.shape, (329 if with_gf else 71,))
                    np.testing.assert_array_equal(output, np.concatenate(blocks))
                    extract.assert_called_once_with(frame, points)
                    ov.return_value.infer.assert_called_once_with(frame, points, geometry)
                    if with_gf:
                        gf.return_value.infer.assert_called_once_with(frame, points, geometry)
                        gf.return_value.infer.return_value = None
                        self.assertIsNone(engine.infer(frame, points, geometry))
                        gf.return_value.infer.return_value = follower
                    else:
                        gf.assert_not_called()
                    extract.return_value = None
                    self.assertIsNone(engine.infer(frame, points, geometry))
                finally:
                    engine.close()
                ov.return_value.close.assert_called_once()
                self.assertEqual(gf.return_value.close.call_count, int(with_gf))


def validation_rows():
    return [
        dict(t=trial * 3 + frame / 10, trial=trial, target=list(target), pred=list(target),
             hit=True, latency_ms=12.0)
        for trial, target in enumerate(CHECK)
        for frame in range(6)
    ]


class EvidenceTests(unittest.TestCase):
    def test_isolated_extreme_jump_blocks_pointer(self):
        rows = validation_rows()
        rows[2].update(pred=[.46,.22],hit=False)
        allowed, diagnostics, _, _ = self.report(rows)
        self.assertFalse(allowed)
        self.assertIn("280 px",diagnostics)

    def test_bad_shifted_pass_cannot_hide_behind_neutral_pass(self):
        rows = validation_rows()
        for r in rows:
            r["seat"] = 0
        shifted = deepcopy(rows)
        for r in shifted:
            r.update(trial=r["trial"]+9, seat=1, t=r["t"]+30)
        for r in shifted[::3]:
            r["pred"][0] += .06
            r["hit"] = False
        combined = rows + shifted
        stage = SimpleNamespace(rows=combined,comparison={FILTERED:combined},
                                profile={"model":{"controls":{}}})
        meta = dict(screen=[1920,1080],protocol="test",expected_trials=18,
                    captured=len(combined),pose_verified=True)
        self.assertFalse(paired_reports(Mock(),meta,stage)[0])
        for r in shifted:
            r.update(pred=r["target"],hit=True)
        self.assertTrue(paired_reports(Mock(),meta,stage)[0])
        meta["pose_verified"] = False
        self.assertFalse(paired_reports(Mock(),meta,stage)[0])

    def report(self, filtered, captured=54):
        rows = validation_rows()
        comparison = {MEDIA_PIPE: deepcopy(rows)}
        if filtered is not None:
            comparison[FILTERED] = filtered
        stage = SimpleNamespace(
            rows=rows, comparison=comparison, profile={"model": {"controls": {MEDIA_PIPE: {}}}},
        )
        meta = dict(screen=[1000, 1800], protocol="Персональная модель", captured=captured)
        original = deepcopy(stage)
        original_meta = deepcopy(meta)
        history = Mock()
        allowed, diagnostics = paired_reports(history, meta, stage)
        self.assertEqual(stage, original)
        self.assertEqual(meta, original_meta)
        reports = {call.args[0]["engine"]: call.args for call in history.add.call_args_list}
        self.assertEqual(history.add.call_count, len(comparison) + 1)
        self.assertEqual(set(reports), {PERSONAL, *comparison})
        self.assertEqual({details["timing"] for details, _ in reports.values()}, {"shared_pipeline"})
        pairs = {details["paired_run"] for details, _ in reports.values()}
        self.assertEqual(len(pairs), 1)
        self.assertTrue(next(iter(pairs)))
        self.assertIn("Ridge", reports[MEDIA_PIPE][0]["protocol"])
        self.assertEqual(reports[PERSONAL][0]["protocol"], meta["protocol"])
        for name, (details, _) in reports.items():
            self.assertIn(name, diagnostics)
            self.assertEqual(details["captured"], captured)
        return allowed, diagnostics, reports, pairs

    def test_gate_uses_filtered_measurements_and_assigns_new_pair_ids(self):
        good = validation_rows()
        allowed, _, reports, pairs = self.report(good)
        self.assertTrue(allowed)
        self.assertEqual(reports[FILTERED][1], good)
        self.assertEqual(reports[FILTERED][0]["valid_trials"], len(CHECK))
        allowed, _, _, next_pairs = self.report(None)
        self.assertFalse(allowed)
        self.assertTrue(pairs.isdisjoint(next_pairs))

    def test_gate_rejects_each_failed_metric_even_with_perfect_raw_and_control(self):
        good = validation_rows()
        sparse, inaccurate, tails, jitter = (deepcopy(good) for _ in range(4))
        for row in sparse[-2:]:
            row.update(pred=None, hit=False)
        for row in inaccurate[:18]:
            row["pred"][0] += 0.06
            row["hit"] = False
        for row in tails:
            row["pred"][1] += 0.07
        for i, row in enumerate(jitter):
            row["pred"][0] += 0.027 * (-1)**i
        for name, rows, captured in (
            ("per-target coverage", sparse, 54),
            ("capture loss", good, 61),
            ("hit rate", inaccurate, 54),
            ("P95", tails, 54),
            ("jitter", jitter, 54),
            ("no data", [], 54),
        ):
            with self.subTest(metric=name):
                allowed, diagnostics, reports, _ = self.report(rows, captured)
                self.assertFalse(allowed)
                if not rows:
                    self.assertIn("нет данных", diagnostics)
                    self.assertEqual(reports[FILTERED][0]["valid_trials"], 0)


class PersonalUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_auto_check_uses_new_targets_and_records_paired_failure(self):
        self.check_training(False)

    def test_opt_in_learns_only_on_calibration_and_can_be_deleted(self):
        self.check_training(True)

    def check_training(self, learning):
        from . import __main__ as ui
        from . import stage as stage_module

        with TemporaryDirectory() as directory:
            home = Path(directory)
            seen = []

            def fit_calibration(groups, targets, with_gf):
                seen.append((list(groups), list(targets), with_gf))
                return fit_personal(groups, targets, with_gf)

            with (
                patch.object(ui, "HOME", home),
                patch.object(Path, "home", return_value=home),
                patch.object(ui, "Worker") as worker,
                patch.object(ui, "Pointer") as pointer,
                patch.object(ui.QMessageBox, "information") as dialog,
                patch.object(ui, "fit_personal", side_effect=fit_calibration) as fit,
            ):
                lab = ui.Lab()
                self.addCleanup(lab.close)
                lab.timer.stop()
                lab.engine.setCurrentText(PERSONAL)
                lab.gf.setChecked(False)
                self.assertFalse(lab.learning.isChecked())
                lab.learning.setChecked(learning)
                self.assertEqual(lab.mode.currentText(), ROUTE)
                lab.worker = Mock()
                self.addCleanup(setattr, lab, "worker", None)
                lab.latest = SimpleNamespace(t=monotonic(), features=features(TRAIN[0], False))
                lab.calibrate.click()
                stage = lab.stage
                self.assertIsNotNone(stage)
                self.assertTrue(stage.isVisible())
                self.assertEqual(stage.targets, TRAIN)
                self.assertFalse(lab.path().exists())
                groups = calibration_groups(False)
                stage.groups.extend(groups)
                stage.index = len(TRAIN) - 1
                stage.advance()
                fit.assert_called_once()
                trained_groups, trained_targets, trained_with_gf = seen[0]
                self.assertEqual(len(trained_groups), len(groups))
                for actual, expected in zip(trained_groups, groups):
                    np.testing.assert_array_equal(actual, expected)
                self.assertEqual(trained_targets, TRAIN)
                self.assertFalse(trained_with_gf)
                self.assertIs(lab.stage, stage)
                self.assertTrue(stage.isVisible())
                self.assertEqual(stage.task, stage_module.SCENARIOS[0])
                self.assertEqual(stage.targets, CHECK)
                self.assertEqual(stage.index, 0)
                self.assertFalse(stage.groups or stage.rows or stage.comparison)
                self.assertFalse(lab.cursor_button.isEnabled())
                profile_path = lab.path()
                profile_json = profile_path.read_bytes()
                neural_json = lab.net_path().read_bytes() if learning else None
                self.assertEqual(json.loads(profile_json), lab.profile)

                lab.worker.capture.count_between.return_value = 6
                for i, target in enumerate(CHECK):
                    start = stage.started + 3 * i
                    stage.since = start
                    stage.painted = [(start, target)]
                    for j in range(6):
                        t = start + stage.grace + 0.05 + j / 10
                        sample = SimpleNamespace(
                            t=t, features=features(target, False) if i < len(CHECK) - 1 else None,
                            obs=SimpleNamespace(features=(0.2,) * 10),
                            latency=12.0, cpu=20.0, ram=100.0, fps=10.0,
                        )
                        with patch.object(stage_module, "monotonic", return_value=t + 0.01):
                            stage.consume(sample)
                    stage.tick(start + stage.duration + 0.3)

                self.assertIsNone(lab.stage)
                self.assertFalse(lab.cursor_button.isEnabled())
                self.assertEqual(fit.call_count, 1)
                self.assertEqual(profile_path.read_bytes(), profile_json)
                self.assertEqual(stage.profile, lab.profile)
                dialog.assert_called_once()
                worker.assert_not_called()
                pointer.assert_not_called()
                reports = lab.history.reports
                saved_reports = [
                    json.loads(path.read_text(encoding="utf-8"))
                    for path in (home / ".gaze-engine-lab").glob("run-*.json")
                ]
                names = {PERSONAL, FILTERED, MEDIA_PIPE, OPENVINO}
                if learning:
                    names.update(("Личная нейросеть","Мой взгляд + 25% сети"))
                    self.assertEqual(lab.net.count,1)
                    self.assertEqual(lab.net_path().read_bytes(),neural_json)
                    with patch.object(ui.QMessageBox,"question",return_value=ui.QMessageBox.StandardButton.Yes):
                        lab.delete_net()
                    self.assertIsNone(lab.net)
                    self.assertFalse(lab.learning.isChecked())
                self.assertFalse(lab.net_path().exists())
                self.assertEqual(len(saved_reports), len(names))
                self.assertCountEqual(saved_reports, reports)
                self.assertEqual(
                    {report["meta"]["engine"] for report in reports},
                    names,
                )
                self.assertEqual(len({report["meta"]["paired_run"] for report in reports}), 1)
                for report in reports:
                    rows = report["rows"]
                    self.assertEqual(len(rows), 54)
                    self.assertEqual(report["meta"]["valid_trials"], 8)
                    self.assertEqual([row["target"] for row in rows[::6]], list(map(list, CHECK)))
                    self.assertTrue(all(row["pred"] is not None for row in rows[:-6]))
                    self.assertTrue(all(row["pred"] is None for row in rows[-6:]))
                    self.assertEqual(
                        [{k: v for k, v in row.items() if k not in ("pred", "hit")} for row in rows],
                        [{k: v for k, v in row.items() if k not in ("pred", "hit")}
                         for row in reports[0]["rows"]],
                    )
                self.app.processEvents()
