"""Calibration models sharing the same fixation-based training interface."""

import numpy as np

from gaze.calibration import CalPoint, GazeCalibrator, _IDW_EPS2

ALGORITHMS = {
    "idw2": "IDW p=2",
    "idw15": "IDW p=1.5",
    "idw1": "IDW p=1",
    "idw": "IDW с настройкой степени",
    "linear": "Линейная регрессия",
    "poly2": "Полином 2-й степени",
}
IDW_POWERS = {"idw2": 2.0, "idw15": 1.5, "idw1": 1.0}


def valid_features(fixation):
    vectors = []
    for sample in fixation["samples"]:
        if sample.get("tracking", True) and sample.get("features") is not None:
            vectors.append(normalize_features(sample["features"]))
    return vectors


def normalize_features(features):
    features = np.asarray(features, dtype=float)
    if features.ndim != 1 or len(features) not in (2, 4, 9) or not np.isfinite(features).all():
        raise ValueError("Ожидаются 2, 4 или 9 конечных признаков взгляда")
    return tuple(features[:4]) if len(features) >= 4 else (*features, 0.5, 0.5)


class Model:
    def __init__(self, name, screen, power=1.5, epsilon=_IDW_EPS2, use_head=True, drift=False):
        if name not in ALGORITHMS:
            raise ValueError("Неизвестный алгоритм")
        self.name = name
        self.screen = np.asarray(screen, dtype=float)
        self.power = IDW_POWERS.get(name, float(power))
        self.epsilon = float(epsilon)
        self.use_head = bool(use_head)
        self.drift = bool(drift)
        if not 0 < self.power <= 10 or not 1e-12 <= self.epsilon <= 10:
            raise ValueError("Недопустимая степень IDW или epsilon")

    def fit(self, fixations):
        fixations = list(fixations)
        points = []
        for fixation in fixations:
            if fixation["role"] != "fit":
                continue
            vectors = valid_features(fixation)
            if vectors:
                points.append(CalPoint(*fixation["target"], vectors))
        if len(points) < 6:
            raise ValueError("Нужно минимум 6 обучающих фиксаций")
        self.drift_hv = self._drift_offset(points, fixations) if self.drift else np.zeros(2)

        if self.name.startswith("idw"):
            self.idw = GazeCalibrator(*self.screen)
            self.idw.points = points
            self.idw.idw_power = self.power
            self.idw._rehydrate()
            if not self.use_head:
                self.idw._active[2:] = False
            # A common factor in all weights cancels after normalization.
            # Rescaling d² makes the core's fixed epsilon equivalent to ours.
            self.idw._scale *= np.sqrt(self.epsilon / _IDW_EPS2)
        else:
            features = np.asarray([point.median_feat()[:4] for point in points])
            self.active = features.std(axis=0) > 0.005
            self.active[:2] = True
            if not self.use_head:
                self.active[2:] = False
            features = features[:, self.active]
            self.mean = features.mean(axis=0)
            self.scale = np.maximum(features.std(axis=0), 0.01)
            basis = self._basis(features)
            targets = np.asarray([(point.sx, point.sy) for point in points])
            # Keep the sim_run5c.py basis for h/v; head terms are linear.
            # A small ridge penalty leaves the intercept unpenalized.
            penalty = np.eye(basis.shape[1]) * 0.01
            penalty[0, 0] = 0
            self.weights = np.linalg.solve(basis.T @ basis + penalty, basis.T @ targets)
        return self

    @staticmethod
    def _drift_offset(points, fixations):
        """Estimate the common shift from repeated labeled anchors (sim4.py)."""
        anchors = {}
        for point in points:
            anchors.setdefault((point.sx, point.sy), []).append(point.median_feat()[:2])
        shifts = {}
        for fixation in fixations:
            target = tuple(fixation["target"])
            if fixation["role"] != "val" or target not in anchors:
                continue
            vectors = valid_features(fixation)
            if vectors:
                shift = np.median(vectors, axis=0)[:2] - np.median(anchors[target], axis=0)
                shifts.setdefault(target, []).append(shift)
        if len(shifts) < 3:
            raise ValueError("Для компенсации дрейфа повтори минимум 3 обучающие точки в проверке")
        return np.median([np.median(items, axis=0) for items in shifts.values()], axis=0)

    def _basis(self, features):
        standardized = (features - self.mean) / self.scale
        columns = [np.ones(len(features)), *standardized.T]
        if self.name == "poly2":
            h, v = standardized[:, :2].T
            columns.extend((h * v, h * h, v * v))
        return np.column_stack(columns)

    def predict(self, features):
        vector = np.asarray(normalize_features(features))
        vector[:2] -= self.drift_hv
        if self.name.startswith("idw"):
            return self.idw.predict(*vector)
        prediction = (self._basis(vector[None, self.active]) @ self.weights)[0]
        return tuple(float(value) for value in np.clip(prediction, 0, self.screen - 1))
