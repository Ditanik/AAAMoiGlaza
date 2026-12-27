"""GazeFollower 1.1.1 MGazeNet inference and OpenCV SVR calibration.

Preprocessing and calibration adapted from GazeFollower by Gancheng Zhu et al.
(CC BY-NC-SA 4.0); see GF.md for source and changes.
"""

from threading import Lock

import cv2
import numpy as np

from .gf_fetch import model_path


FEATURE_COUNT = 258
_PATCH_SIZES = (224, 112, 112)
_LIP = [61, 91, 14, 178, 402, 324, 95]


def _eye_box(points, first, last, pad):
    (x0, y0), (x1, y1) = points[[first, last]]
    if x1 <= x0:
        return None
    left, right = x0 - pad, x1 + pad
    height = (right - left) * 0.75
    center_y = (y0 + y1) / 2
    return int(left), int(center_y - height * 0.6), int(right), int(center_y + height * 0.4)


def _boxes(points, width, height):
    if (
        points is None
        or points.ndim != 2
        or points.shape[1] != 2
        or len(points) < 468
        or not np.isfinite(points).all()
    ):
        return None

    # Upstream rounds MediaPipe's pixel coordinates before computing boxes.
    points = np.rint(points)
    min_x, min_y = np.maximum(points.min(axis=0), 0)
    max_x, max_y = np.minimum(points.max(axis=0), (width, height))
    if max_x <= min_x or max_y <= min_y or points[_LIP, 1].mean() >= height:
        return None
    delta = ((max_x - min_x) - (max_y - min_y)) / 4
    left, top = max(0, min_x + delta), max(0, min_y - delta)
    right, bottom = max_x - delta, max_y + delta
    face = (
        int(left),
        int(top),
        int(right if right <= width else width - 1),
        int(bottom if bottom <= height else height - 1),
    )
    if face[2] <= face[0] or face[3] <= face[1]:
        return None

    pad = abs(points[362, 0] - points[133, 0]) / 100 * 20
    left_eye = _eye_box(points, 33, 133, pad)
    right_eye = _eye_box(points, 362, 263, pad)
    for eye in (left_eye, right_eye):
        if eye is None:
            return None
        x0, y0, x1, y1 = eye
        if not (0 < x0 < x1 < width and 0 < y0 < y1 < height):
            return None
    return face, left_eye, right_eye


def _inputs(frame, points):
    height, width = frame.shape[:2]
    boxes = _boxes(points, width, height)
    if boxes is None:
        return None
    patches, rect = [], []
    for (x0, y0, x1, y1), size in zip(boxes, _PATCH_SIZES):
        bgr = cv2.resize(frame[y0:y1, x0:x1], (size, size))
        patches.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255)
        rect.extend((x1 - x0, y1 - y0, x0, y0))
    patches[2] = cv2.flip(patches[2], 1)
    normalized_rect = np.asarray(rect, np.float32) / np.array([width, height] * 6, np.float32)
    return (*patches, normalized_rect.reshape(1, 12))


class Engine:
    def __init__(self):
        path = model_path()
        try:
            import MNN
        except ImportError as exc:
            raise RuntimeError("Для GazeFollower 1 установите MNN==3.6.2.") from exc

        config = {"precision": "low", "backend": 0, "numThread": 4}
        self._runtime = MNN.nn.create_runtime_manager((config,))
        self._module = MNN.nn.load_module_from_file(
            str(path),
            ["face", "left", "right", "rect"],
            ["output_0"],
            runtime_manager=self._runtime,
        )
        self._variables = [
            MNN.expr.placeholder((1, size, size, 3), MNN.expr.NHWC) for size in _PATCH_SIZES
        ] + [MNN.expr.placeholder((1, 12))]
        self._lock = Lock()

    def infer(self, frame_bgr, points, geometry):
        """Return the raw 258 float32 model values, or None for an unusable frame."""
        if (
            frame_bgr.ndim != 3
            or frame_bgr.shape[2] != 3
            or not frame_bgr.size
            or frame_bgr.dtype != np.uint8
        ):
            return None
        inputs = _inputs(frame_bgr, points)
        if inputs is None:
            return None
        with self._lock:
            if self._module is None:
                return None
            for variable, value in zip(self._variables, inputs):
                variable.write(value)
            outputs = self._module.onForward(self._variables)
            if not outputs:
                return None
            features = np.array(outputs[0].read(), dtype=np.float32, copy=True).reshape(-1)
        if features.size != FEATURE_COUNT or not np.isfinite(features).all():
            return None
        return features

    def close(self):
        with self._lock:
            self._variables = []
            self._module = None
            self._runtime = None


class NativeCalibration:
    """GazeFollower's two EPS-SVR regressors for labeled, normalized target XY."""

    def __init__(self):
        self._models = None

    def fit(self, features, targets):
        """Fit both screen axes from a matrix of features and return self."""
        x = np.ascontiguousarray(features, dtype=np.float32)
        y = np.asarray(targets, dtype=np.float32)
        if (
            x.ndim != 2
            or x.shape[1] != FEATURE_COUNT
            or len(x) < 2
            or y.shape != (len(x), 2)
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
            or np.any(np.ptp(y, axis=0) == 0)
        ):
            raise ValueError("Нужны конечные массивы (N, 258) и (N, 2), с целями по обеим осям.")

        models = []
        for axis in range(2):
            svr = cv2.ml.SVM.create()
            svr.setType(cv2.ml.SVM_EPS_SVR)
            svr.setKernel(cv2.ml.SVM_RBF)
            svr.setC(1.0)
            svr.setGamma(0.005)
            svr.setP(0.001)
            svr.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, 10000, 1e-4))
            if not svr.train(x, cv2.ml.ROW_SAMPLE, np.ascontiguousarray(y[:, [axis]])):
                raise RuntimeError("Не удалось обучить OpenCV SVR.")
            models.append(svr)
        self._models = tuple(models)
        return self

    def predict(self, features):
        """Predict unclipped XY for one (258,) vector or a batch (N, 258)."""
        models = self._models
        if models is None:
            raise RuntimeError("Сначала обучите SVR через fit(features, targets).")
        x = np.asarray(features, dtype=np.float32)
        rows = np.ascontiguousarray(np.atleast_2d(x))
        if (
            rows.ndim != 2
            or rows.shape[1] != FEATURE_COUNT
            or not len(rows)
            or not np.isfinite(rows).all()
        ):
            raise ValueError("Ожидался конечный массив (258,) или (N, 258).")
        predictions = np.column_stack([svr.predict(rows)[1].ravel() for svr in models])
        return predictions[0] if x.ndim == 1 else predictions

    def dumps(self):
        """Return the two trained OpenCV models as one XML string for local profiles."""
        models = self._models
        if models is None:
            raise RuntimeError("Сначала обучите SVR через fit(features, targets).")
        storage = cv2.FileStorage("svr.xml", cv2.FileStorage_WRITE | cv2.FileStorage_MEMORY)
        try:
            for name, svr in zip(("svr_x", "svr_y"), models):
                svr.write(storage, name)
            return storage.releaseAndGetString()
        finally:
            storage.release()

    @classmethod
    def loads(cls, payload):
        """Restore a model from XML previously produced by dumps()."""
        if not isinstance(payload, str) or not payload.startswith('<?xml version="1.0"?>'):
            raise ValueError("Ожидался XML профиля GazeFollower 1.")
        models = []
        storage = cv2.FileStorage()
        try:
            if not storage.open(payload, cv2.FileStorage_READ | cv2.FileStorage_MEMORY):
                raise ValueError("Не удалось открыть XML профиля GazeFollower 1.")
            for name in ("svr_x", "svr_y"):
                node = storage.getNode(name)
                if node.empty():
                    raise ValueError(f"В профиле отсутствует {name}.")
                svr = cv2.ml.SVM.create()
                svr.read(node)
                if (
                    not svr.isTrained()
                    or svr.getVarCount() != FEATURE_COUNT
                    or svr.getType() != cv2.ml.SVM_EPS_SVR
                    or svr.getKernelType() != cv2.ml.SVM_RBF
                ):
                    raise ValueError(f"Несовместимая SVR-модель {name}.")
                models.append(svr)
        except cv2.error as exc:
            raise ValueError("Некорректный XML профиля GazeFollower 1.") from exc
        finally:
            storage.release()
        calibration = cls()
        calibration._models = tuple(models)
        return calibration
