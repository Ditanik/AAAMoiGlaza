"""Synthetic validation tests for saved profile schemas; no private data is read."""

from copy import deepcopy
import json
import unittest

import numpy as np

from . import calibration
from .personal import PERSONAL, ROUTE, TRAIN, fit_personal
from .profile_check import validate
from .test_calibration import binocular_features, moving_samples
from .test_personal import calibration_groups


BASE = "AAAMoiGlaza · MediaPipe"
OV = "OpenVINO · ADAS 0002"
GF = "GazeFollower 1"
MOTION = "Движение · 6 проходов"


def make_key(engine, protocol, route="9 точек", **extra):
    key = dict(
        version=2 if engine == PERSONAL else 1,
        engine=engine,
        device="CPU",
        camera=0,
        display=r"\\\\.\\DISPLAY1",
        screen=[1280, 720],
        protocol=protocol,
        route=route,
    )
    key.update(extra)
    return key


def saveable(data):
    return json.loads(json.dumps(data, allow_nan=False))


class ProfileCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.targets = calibration.GRID
        cls.groups = [
            np.tile(binocular_features(xy), (7, 1)) for xy in cls.targets
        ]
        cls.personal = {
            with_gf: saveable(
                fit_personal(calibration_groups(with_gf), TRAIN, with_gf)
            )
            for with_gf in (False, True)
        }

    def personal_profile(self, with_gf, **model_fields):
        key = make_key(
            PERSONAL,
            "Персональная модель",
            route=ROUTE,
            with_gf=with_gf,
            hd=True,
        )
        model = deepcopy(self.personal[with_gf])
        model.update(deepcopy(model_fields))
        data = dict(key=key, model=model, calibration_s=12.5)
        return key, saveable(data)

    def ridge_profile(self, dim, engine=BASE, **extra):
        rng = np.random.default_rng(7)
        targets = np.asarray(self.targets)
        model = calibration.ridge(rng.normal(size=(9, dim)), targets, 0.15)
        key = make_key(engine, "Общий Ridge")
        key.update(extra)
        data = dict(key=key, model=model, calibration_s=8.0)
        return key, saveable(data)

    def native_profile(self):
        key = make_key(BASE, "Штатный AAAMoiGlaza")
        model = calibration.train(self.groups, self.targets, native=True)
        return key, saveable(dict(key=key, model=model, calibration_s=9.0))

    def svr_profile(self):
        targets = np.array(
            [(x, y) for x in (0.05, 0.5, 0.95) for y in (0.1, 0.5, 0.9)]
        )
        features = np.zeros((len(targets), 258))
        features[:, 10:12] = targets * 20
        groups = [np.tile(row, (7, 1)) for row in features]
        model = calibration.train(groups, targets, native="GF")
        key = make_key(GF, "Штатный GazeFollower SVR")
        return key, saveable(dict(key=key, model=model, calibration_s=6.0))

    def gazetrack_profile(self):
        groups = [
            np.tile(np.resize(np.asarray(xy) * 10, 4), (7, 1))
            for xy in self.targets
        ]
        screen = [1500, 950]
        key = make_key("gazetrack", "Gazetrack · полином LOO", screen=screen)
        model = calibration.train(groups, self.targets, native=key)
        return key, saveable(dict(key=key, model=model, calibration_s=7.0))

    def assert_bad(self, data, key):
        with self.assertRaises(ValueError):
            validate(data, key)

    def test_base_personal_71_and_329_and_optional_corrections(self):
        for with_gf in (False, True):
            with self.subTest(with_gf=with_gf):
                key, data = self.personal_profile(with_gf)
                validate(data, key)
                corrected = deepcopy(data)
                corrected["model"]["alignment"] = [[1, 0], [0, 1], [0, 0]]
                corrected["model"]["head"] = {
                    "origin": [0, 0],
                    "coef": [[0, 0], [0, 0]],
                    "radius": [0.1, 0.1],
                }
                corrected["head_fit"] = "realign"
                corrected["alignment_s"] = 12.5
                validate(corrected, key)

    def test_general_ridge_all_engine_dimensions_and_motion(self):
        for engine, dim in (
            (BASE, 10),
            (OV, 3),
            (GF, 258),
            ("gazetrack", 4),
            ("gazemap", 2),
        ):
            with self.subTest(engine=engine):
                key, data = self.ridge_profile(dim, engine=engine)
                validate(data, key)
        key = make_key("gazemap", "Общий Ridge", route=MOTION)
        model = calibration.fit_paths(moving_samples())
        validate(saveable(dict(key=key, model=model, calibration_s=20.0)), key)

    def test_native_protocols(self):
        for key, data in (
            self.native_profile(),
            self.svr_profile(),
            self.gazetrack_profile(),
        ):
            with self.subTest(protocol=key["protocol"]):
                validate(data, key)

    def test_top_level_errors(self):
        key, good = self.personal_profile(False)
        for bad in (None, [], "profile", 3):
            with self.subTest(bad=type(bad).__name__):
                self.assert_bad(bad, key)
        self.assert_bad(good, {**key, "route": "другое"})
        for field in ("key", "model", "calibration_s"):
            data = deepcopy(good)
            data.pop(field)
            with self.subTest(missing=field):
                self.assert_bad(data, key)
        for value in (float("nan"), float("inf"), -1, True, "1"):
            data = deepcopy(good)
            data["calibration_s"] = value
            with self.subTest(calibration_s=value):
                self.assert_bad(data, key)

    def test_personal_field_dimension_and_finite_errors(self):
        for with_gf in (False, True):
            key, good = self.personal_profile(with_gf)
            bad_cases = []
            data = deepcopy(good)
            data["model"]["personal"].pop("eyes:0.06")
            bad_cases.append(data)
            data = deepcopy(good)
            data["model"]["personal"].pop("iris:0.04")
            bad_cases.append(data)
            data = deepcopy(good)
            data["model"]["personal"]["iris:0.04"]["params"][0].append(0.0)
            bad_cases.append(data)
            data = deepcopy(good)
            data["model"]["personal"]["iris:0.04"]["weight"][0] = float("nan")
            bad_cases.append(data)
            data = deepcopy(good)
            data["model"]["personal"]["iris:0.04"]["params"][1][0][0] = float("inf")
            bad_cases.append(data)
            data = deepcopy(good)
            data["model"]["personal"]["iris:0.04"]["params"][1][0][0] = "1"
            bad_cases.append(data)
            data = deepcopy(good)
            data["model"]["personal"]["iris:0.04"].pop("cv_rmse")
            bad_cases.append(data)
            data = deepcopy(good)
            data["model"]["controls"].pop("MediaPipe")
            data["model"].pop("controls")
            bad_cases.append(data)
            data = deepcopy(good)
            data["model"]["controls"]["MediaPipe"]["weights"].pop()
            bad_cases.append(data)
            data = deepcopy(good)
            data["model"]["with_gf"] = not with_gf
            bad_cases.append(data)
            data = deepcopy(good)
            data["model"]["alignment"] = [[1, 0], [0, 1]]
            bad_cases.append(data)
            data = deepcopy(good)
            data["model"]["head"] = {"origin": [0, 0], "coef": [[0, 0], [0, 0]]}
            data["head_fit"] = "full"
            data["alignment_s"] = 5.0
            bad_cases.append(data)
            data = deepcopy(good)
            data["model"]["head"] = {
                "origin": [0, 0],
                "coef": [[0, 0], [0, 0]],
                "radius": [0.1, 0.1],
            }
            bad_cases.append(data)
            for i, bad in enumerate(bad_cases):
                with self.subTest(with_gf=with_gf, case=i):
                    self.assert_bad(bad, key)
            with self.subTest(with_gf=with_gf, selector="ridge"):
                data = deepcopy(good)
                data["model"] = self.ridge_profile(10)[1]["model"]
                self.assert_bad(data, key)

    def test_ridge_errors(self):
        key, good = self.ridge_profile(10)
        bad_cases = []
        data = deepcopy(good)
        data["model"]["weights"].pop()
        bad_cases.append(data)
        data = deepcopy(good)
        data["model"]["center"].pop()
        bad_cases.append(data)
        data = deepcopy(good)
        data["model"].pop("penalty")
        bad_cases.append(data)
        data = deepcopy(good)
        data["model"]["penalty"] = 0
        bad_cases.append(data)
        data = deepcopy(good)
        data["model"]["weights"][0][0] = float("nan")
        bad_cases.append(data)
        data = deepcopy(good)
        data["model"]["weights"][0][0] = True
        bad_cases.append(data)
        data = deepcopy(good)
        data["model"]["personal"] = {}
        bad_cases.append(data)
        data = deepcopy(good)
        data["model"]["lag_s"] = 0.12
        bad_cases.append(data)
        for i, bad in enumerate(bad_cases):
            with self.subTest(case=i):
                self.assert_bad(bad, key)
        motion_key, motion_good = self.ridge_profile(10, route=MOTION)
        motion_good["model"].update(lag_s=0.12, cv_error=0.25)
        validate(motion_good, motion_key)
        for field in ("lag_s", "cv_error"):
            data = deepcopy(motion_good)
            data["model"].pop(field)
            self.assert_bad(data, motion_key)
        data = deepcopy(motion_good)
        data["model"]["lag_s"] = float("nan")
        self.assert_bad(data, motion_key)

    def test_native_errors(self):
        key, good = self.native_profile()
        bad_cases = []
        data = deepcopy(good)
        data["model"]["native"].pop("bias")
        bad_cases.append(data)
        data = deepcopy(good)
        data["model"]["native"]["anchors"][0][0] = float("nan")
        bad_cases.append(data)
        data = deepcopy(good)
        data["model"]["native"]["coefficients"].pop()
        bad_cases.append(data)
        data = deepcopy(good)
        data["model"]["native"]["algorithm"] = "ridge"
        bad_cases.append(data)
        data = deepcopy(good)
        data["model"]["native"]["repairs"] = [[0, 0, 0, 0]]
        bad_cases.append(data)
        data = deepcopy(good)
        data["model"]["native"]["vertical_mix"] = 2
        bad_cases.append(data)
        data = deepcopy(good)
        data["model"]["svr"] = "x"
        bad_cases.append(data)
        for i, bad in enumerate(bad_cases):
            with self.subTest(case=i):
                self.assert_bad(bad, key)

    def test_svr_errors(self):
        key, good = self.svr_profile()
        payload = good["model"]["svr"]
        bad_cases = [
            {**good["model"], "svr": "not xml"},
            {**good["model"], "svr": payload.replace("svr_y", "other")},
            {**good["model"], "svr": payload.replace("<var_count>258</var_count>", "<var_count>257</var_count>", 1)},
            {**good["model"], "svr": payload.replace("</opencv_storage>", " nan </opencv_storage>")},
        ]
        for i, model in enumerate(bad_cases):
            with self.subTest(case=i):
                self.assert_bad(dict(key=key, model=model, calibration_s=6.0), key)

    def test_gazetrack_errors(self):
        key, good = self.gazetrack_profile()
        bad_cases = []
        data = deepcopy(good)
        data["model"]["gazetrack"].pop()
        bad_cases.append(data)
        data = deepcopy(good)
        data["model"]["gazetrack"][2][0] = [4]
        bad_cases.append(data)
        data = deepcopy(good)
        data["model"]["gazetrack"][3].pop()
        bad_cases.append(data)
        data = deepcopy(good)
        data["model"]["gazetrack"][1][0] = 0
        bad_cases.append(data)
        data = deepcopy(good)
        data["model"]["screen"] = [0, 950]
        bad_cases.append(data)
        data = deepcopy(good)
        data["model"]["screen"] = [1000, 950]
        bad_cases.append(data)
        data = deepcopy(good)
        data["model"]["gazetrack"][4][0] = float("inf")
        bad_cases.append(data)
        for i, bad in enumerate(bad_cases):
            with self.subTest(case=i):
                self.assert_bad(bad, key)


if __name__ == "__main__":
    unittest.main()
