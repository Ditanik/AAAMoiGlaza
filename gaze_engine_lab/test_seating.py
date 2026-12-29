import json
import unittest
import numpy as np

from . import seating
from .calibration import CHECK, GRID, predict
from .profile_check import validate
from .head import mismatch
from .test_personal import features


def samples(with_gf=False):
    groups = []
    for dx, dy, ratio in [(0,0,1), (.04,0,1), (-.04,0,1), (0,-.04,1),
                          (0,.04,1), (0,0,1.08), (0,0,.92)]:
        for target in GRID:
            row = features(np.array(target)+[3*dx+ratio-1, 3*dy], with_gf)
            row[7:10] = [.5+dx, .5+dy, .24*ratio]
            groups.append(np.tile(row, (8,1)))
    return groups


class SeatingTests(unittest.TestCase):
    def test_paired_correction_and_profile_roundtrip(self):
        self.assertFalse(set(seating.TARGETS) & set(CHECK))
        for gf in (False, True):
            groups = samples(gf)
            model = json.loads(json.dumps(seating.fit_seats(groups, gf)))
            key = dict(route=seating.ROUTE, engine="Мой взгляд", with_gf=gf)
            profile = dict(key=key, model=model, calibration_s=150)
            validate(profile, key)
            self.assertFalse(any(mismatch(model,g[0]) for g in groups))
            outside = groups[0][0].copy()
            outside[7] += .06
            self.assertTrue(mismatch(model, outside))
            base = {k:v for k,v in model.items() if k != "seating"}
            def drift(m):
                points = [predict(m,g[0]) for g in groups]
                return np.std(np.reshape(points, (7,9,2)), 0).mean()
            self.assertLess(drift(model), drift(base))
            model["seating"]["scale"][0] = 0
            with self.assertRaises(ValueError):
                validate(profile, key)

    def test_unmeasured_movement_keeps_standard_personal_model(self):
        groups = samples()
        with self.assertRaises(ValueError):
            seating.fit_seats(groups[:-1], False)
        groups = [g.copy() for g in groups[:len(GRID)] * len(seating.CUES)]
        for i, g in enumerate(groups):
            g[:, 7] += .003 * np.sin(i)
        model = seating.fit_seats(groups, False)
        self.assertIn("personal", model)
        self.assertNotIn("seating", model)
        self.assertTrue(np.all(np.isfinite(predict(model, groups[0][0]))))

    def test_correction_uses_measured_motion_without_prescribed_rounds(self):
        groups = [g.copy() for g in samples()[:len(GRID)] * len(seating.CUES)]
        for i, target in enumerate(seating.TARGETS):
            # The direction changes inside each round; no round starts in
            # a prescribed posture, and there is no vertical/scale motion.
            shift = .04 * (-1 if i % 2 else 1)
            row = features(np.array(target) + [3 * shift, 0], False)
            row[7:10] = [.5 + shift, .5, .24]
            groups[i][:] = row
        model = seating.fit_seats(groups, False)
        weights = np.array(model["seating"]["weights"])
        self.assertGreater(abs(weights[3, 0]), 0.)
        np.testing.assert_array_equal(weights[[0, 1, 2, 4, 5]], np.zeros((5, 2)))

    def test_intermediate_displacements_on_unseen_targets(self):
        model = seating.fit_seats(samples(), False)
        base = {k:v for k,v in model.items() if k != "seating"}
        errors, baseline = [], []
        for dx,dy in ((.02,.01),(-.015,.025),(.025,-.02)):
            for target in CHECK:
                row = features(np.array(target)+[3*dx,3*dy],False)
                row[7:9] = [.5+dx,.5+dy]
                errors.append(np.linalg.norm(predict(model,row)-target))
                baseline.append(np.linalg.norm(predict(base,row)-target))
        self.assertLess(np.median(errors),np.median(baseline))

    def test_report_separates_error_from_bias_between_passes(self):
        rows = self.check_rows()
        text = seating.report(rows,[1000,600])
        self.assertIn("Сдвиг на тех же целях: 100 px",text)
        self.assertIn("Обычно: 0 px",text)

    def check_rows(self):
        groups = samples()
        return [dict(trial=i, seat=seat, seat_ok=True, target=target,
                     pred=(np.array(target) + [.1 if seat else 0., 0.]).tolist(),
                     pose=groups[seat * len(GRID)][0, 4:10].tolist())
                for i, (seat, target) in enumerate(zip(seating.CHECK_POSES, seating.CHECK_TARGETS))
                for _ in range(10)]

    def test_check_requires_coverage_and_real_displacement(self):
        rows = self.check_rows()
        self.assertTrue(seating.verified(rows))
        for r in rows[170:173]:
            r["seat_ok"] = False
        self.assertFalse(seating.verified(rows))
        rows = self.check_rows()
        for r in rows[90:]:
            r["pose"] = rows[0]["pose"]
        self.assertFalse(seating.verified(rows))
