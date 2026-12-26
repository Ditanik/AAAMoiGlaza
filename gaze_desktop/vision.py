"""Local camera capture, face geometry, and per-frame quality estimates."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import logging
import math
from pathlib import Path
import sys
from threading import Condition, Thread
import time

import cv2
import numpy as np
from PyQt6.QtCore import QThread
from PyQt6.QtGui import QImage


MODEL_PATH = Path(__file__).resolve().parents[1] / "aaaglaza" / "models" / "face_landmarker.task"
FEATURE_NAMES = (
    "image_left_iris_x", "image_left_iris_y",
    "image_right_iris_x", "image_right_iris_y",
    "head_yaw", "head_pitch", "head_roll", "face_x", "face_y", "face_scale",
)

# MediaPipe indices, in image order. Use lid height only for quality,
# since using it as a coordinate mixes gaze with squinting and blinks.
_EYES = (
    (33, 133, 468, ((159, 145), (158, 144), (157, 153)), "eyeBlinkRight"),
    (362, 263, 473, ((386, 374), (385, 373), (384, 380)), "eyeBlinkLeft"),
)
_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Observation:
    timestamp: float
    features: tuple[float, ...] | None
    quality: float
    closed: bool
    message: str
    frame: QImage | None = None
    processing_ms: float = 0.0
    fps: float = 0.0
    eye_closed: tuple[bool, bool] = (False, False)
    latency_ms: float = 0.0
    capture_fps: float | None = None
    capture_size: tuple[int, int] | None = None


def _ramp(value: float, minimum: float, good: float) -> float:
    return max(0.0, min(1.0, (value - minimum) / (good - minimum)))


def _eye(points, corners, iris_index, lids):
    a, b = points[list(corners)]
    axis = b - a
    if axis[0] < 0:
        axis = -axis
    width_squared = float(axis @ axis)
    if width_squared < 1:
        return 0.5, 0.5, 0.0, 0.0
    iris = points[iris_index:iris_index + 5].mean(axis=0)
    offset = iris - (a + b) / 2
    width = math.sqrt(width_squared)
    aperture = sum(float(np.linalg.norm(points[top] - points[bottom]))
                   for top, bottom in lids) / (len(lids) * width)
    return (
        float(0.5 + axis @ offset / width_squared),
        float(0.5 + (axis[0] * offset[1] - axis[1] * offset[0]) / width_squared),
        aperture,
        width,
    )


def _head_angles(matrix) -> tuple[float, float, float]:
    rotation = np.asarray(matrix)[:3, :3]
    sizes = np.linalg.norm(rotation, axis=0)
    if not np.isfinite(rotation).all() or np.any(sizes < 1e-6):
        raise ValueError("Invalid face transformation")
    rotation = rotation / sizes
    return (
        math.asin(max(-1.0, min(1.0, -float(rotation[2, 0])))),
        math.atan2(rotation[2, 1], rotation[2, 2]),
        math.atan2(rotation[1, 0], rotation[0, 0]),
    )


def _face_light(gray, points) -> float:
    boundary = points[[10, 152, 234, 454]]
    height, width = gray.shape
    low = np.maximum(0, boundary.min(axis=0).astype(int))
    high = np.minimum((width, height), boundary.max(axis=0).astype(int))
    roi = gray[low[1]:high[1], low[0]:high[0]]
    if roi.size == 0:
        return 0.0
    sample = cv2.resize(roi, (64, 64), interpolation=cv2.INTER_AREA)
    brightness = float(sample.mean())
    lit = _ramp(brightness, 16, 48)
    exposed = min(
        _ramp(247 - brightness, 7, 37),
        _ramp(float(np.mean((sample > 12) & (sample < 244))), 0.25, 0.8),
    )
    contrast = 0.5 + 0.5 * _ramp(float(sample.std()), 5, 20)
    return min(lit, exposed, contrast)


class VisionPipeline:
    """Processes raw BGR frames with a single local Face Landmarker."""

    def __init__(self, model_path: Path = MODEL_PATH):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode

        self._mp = mp
        self._landmarker = FaceLandmarker.create_from_options(FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.55,
            min_face_presence_confidence=0.55,
            min_tracking_confidence=0.55,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        ))
        self._last_ms = -1
        self._open_aperture = [0.24, 0.24]
        self._frames = deque(maxlen=50)

    def close(self):
        self._landmarker.close()

    def _eye_is_closed(self, side: int, aperture: float, score: float, quality: float) -> bool:
        baseline = self._open_aperture[side]
        closed = (
            score >= 0.62 or aperture < 0.10
            or aperture < baseline * 0.49
            or (score >= 0.34 and aperture < baseline * 0.75)
        )
        if not closed and score < 0.18 and quality >= 0.64:
            baseline += (min(aperture, 0.38) - baseline) * 0.03
            self._open_aperture[side] = max(0.15, baseline)
        return closed

    def _estimate(self, rgb, gray, timestamp_ms):
        if float(gray[::8, ::8].max()) <= 12:
            return None, 0.0, (False, False), "Добавь свет или открой шторку камеры"
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        if not result.face_landmarks:
            message = "Посмотри в сторону камеры"
            if float(gray[::8, ::8].mean()) < 36:
                message = "Добавь свет перед лицом"
            return None, 0.0, (False, False), message
        if len(result.face_landmarks[0]) < 478 or not len(result.facial_transformation_matrixes):
            return None, 0.0, (False, False), "В кадре должны быть видны оба глаза"

        height, width = gray.shape
        points = np.array([(p.x * width, p.y * height) for p in result.face_landmarks[0]])
        if not np.isfinite(points).all():
            return None, 0.0, (False, False), "Поверни лицо к камере"
        left, right = [
            _eye(points, (a, b), iris, lids) for a, b, iris, lids, _ in _EYES
        ]
        try:
            yaw, pitch, roll = _head_angles(result.facial_transformation_matrixes[0])
        except ValueError:
            return None, 0.0, (False, False), "Поверни лицо к камере"
        center = (points[33] + points[263]) / (2 * np.array([width, height]))
        scale = np.linalg.norm(points[33] - points[263]) / width

        light = _face_light(gray, points)
        size = _ramp(min(left[3], right[3]), 8, 24)
        pose = min(
            _ramp(math.radians(52) - abs(yaw), 0, math.radians(28)),
            _ramp(math.radians(52) - abs(pitch), 0, math.radians(26)),
        )
        eye_points = points[[33, 133, 362, 263]]
        in_frame = bool(np.all(eye_points >= 2) and np.all(eye_points < (width - 2, height - 2)))
        quality = min(light, size, pose) if in_frame else 0.0
        scores = {
            entry.category_name: entry.score for entry in result.face_blendshapes[0]
        } if result.face_blendshapes else {}
        closed = (
            self._eye_is_closed(0, left[2], scores.get(_EYES[0][4], 0.0), quality),
            self._eye_is_closed(1, right[2], scores.get(_EYES[1][4], 0.0), quality),
        )
        if not in_frame:
            return None, quality, closed, "Расположи оба глаза в кадре"
        if quality < 0.60:
            if quality == light:
                return None, quality, closed, "Поправь свет перед лицом"
            if quality == size:
                return None, quality, closed, "Подвинься ближе к камере"
            return None, quality, closed, "Поверни лицо к камере"
        if any(closed):
            return None, quality, closed, "Глаза закрыты" if all(closed) else "Открой оба глаза"
        if any(not -0.05 <= v <= 1.05 for v in (left[0], left[1], right[0], right[1])):
            return None, 0.0, closed, "В кадре должны быть видны оба глаза"

        features = (*left[:2], *right[:2], yaw, pitch, roll,
                    float(center[0]), float(center[1]), float(scale))
        return features, quality, closed, "Глаза в кадре"

    def process(self, bgr: np.ndarray, timestamp: float | None = None, preview=True) -> Observation:
        start = time.monotonic()
        timestamp = start if timestamp is None else timestamp
        timestamp_ms = max(self._last_ms + 1, int(timestamp * 1000))
        self._last_ms = timestamp_ms

        height, width = bgr.shape[:2]
        if max(width, height) > 640:
            ratio = 640 / max(width, height)
            bgr = cv2.resize(bgr, (round(width * ratio), round(height * ratio)),
                             interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        features, quality, closed, message = self._estimate(rgb, gray, timestamp_ms)

        thumbnail = None
        if preview:
            ratio = min(320 / rgb.shape[1], 240 / rgb.shape[0], 1)
            scaled = cv2.resize(rgb, (round(rgb.shape[1] * ratio), round(rgb.shape[0] * ratio)),
                                interpolation=cv2.INTER_AREA)
            scaled = cv2.flip(scaled, 1)
            thumbnail = QImage(scaled.data, scaled.shape[1], scaled.shape[0],
                               scaled.strides[0], QImage.Format.Format_RGB888).copy()
        finished = time.monotonic()
        self._frames.append(finished)
        span = self._frames[-1] - self._frames[0]
        fps = (len(self._frames) - 1) / span if span > 0 else 0.0
        return Observation(
            timestamp=timestamp, features=features, quality=quality, closed=all(closed),
            message=message, frame=thumbnail, processing_ms=(finished - start) * 1000,
            fps=fps, eye_closed=closed, latency_ms=(finished - timestamp) * 1000,
            capture_size=(width, height),
        )


class Camera(QThread):
    """Camera reader and analysis worker sharing a one-frame mailbox."""

    def __init__(self, index: int, parent=None):
        super().__init__(parent)
        self.index = index
        self.status = "Подключаем камеру"
        self.error: str | None = None
        self.preview = True
        self._observation: Observation | None = None
        self._changed = Condition()
        self._pending: tuple[float, np.ndarray, float | None] | None = None
        self._capture_error: str | None = None

    def snapshot(self) -> Observation | None:
        return None if self.isInterruptionRequested() else self._observation

    def stop(self):
        self.requestInterruption()
        with self._changed:
            self._changed.notify_all()

    def _capture(self):
        cap = None
        failure = None
        try:
            cap = cv2.VideoCapture()
            backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
            if not cap.open(self.index, backend):
                raise RuntimeError(f"Камера {self.index + 1} недоступна. Проверь подключение и разрешения.")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            arrivals = deque(maxlen=96)
            last_frame = time.monotonic()
            while not self.isInterruptionRequested():
                ok, frame = cap.read()
                now = time.monotonic()
                if ok and frame is not None and frame.size:
                    last_frame = now
                    arrivals.append(now)
                    while len(arrivals) > 2 and now - arrivals[1] >= 1.5:
                        arrivals.popleft()
                    span = now - arrivals[0]
                    rate_ready = span > 0 and (span >= .8 or len(arrivals) >= 24)
                    capture_fps = (len(arrivals) - 1) / span if rate_ready else None
                    with self._changed:
                        self._pending = (now, frame, capture_fps)
                        self._changed.notify()
                elif now - last_frame >= 1.8:
                    raise RuntimeError("Камера перестала отдавать изображение. Проверь подключение.")
                else:
                    time.sleep(0.03)
        except RuntimeError as exc:
            failure = str(exc)
        except Exception:
            _LOG.exception("Camera read failed")
            failure = "Не удалось получить изображение с камеры"
        finally:
            try:
                if cap is not None:
                    cap.release()
            finally:
                with self._changed:
                    self._capture_error = failure
                    self._changed.notify_all()

    def run(self):
        self._observation = None
        self._pending = None
        self._capture_error = None
        self.error = None
        self.status = "Подключаем камеру"
        reader = Thread(target=self._capture, name="gaze-camera", daemon=True)
        reader.start()
        pipeline = None
        try:
            while not self.isInterruptionRequested():
                with self._changed:
                    self._changed.wait_for(
                        lambda: (self._pending is not None or self._capture_error is not None
                                 or self.isInterruptionRequested()), timeout=0.2,
                    )
                    pending, self._pending = self._pending, None
                    failure = self._capture_error
                if failure:
                    self.error = failure
                    break
                if pending is None or self.isInterruptionRequested():
                    continue
                if pipeline is None:
                    self.status = "Готовим отслеживание взгляда"
                    pipeline = VisionPipeline()
                    # Model initialization can take longer than a capture interval.
                    with self._changed:
                        if self._pending is not None:
                            pending, self._pending = self._pending, None
                timestamp, frame, capture_fps = pending
                observation = pipeline.process(frame, timestamp, preview=self.preview)
                message = observation.message
                if capture_fps is not None and capture_fps < 15 and observation.features is not None:
                    message = "Камера даёт мало кадров. Попробуй добавить свет перед лицом."
                self._observation = replace(observation, capture_fps=capture_fps, message=message)
                self.status = "Камера работает"
        except Exception:
            _LOG.exception("Vision pipeline failed")
            self.error = "Не удалось запустить отслеживание взгляда"
        finally:
            self.requestInterruption()
            self._observation = None
            self.status = self.error or "Камера выключена"
            try:
                if pipeline is not None:
                    pipeline.close()
            finally:
                reader.join()
