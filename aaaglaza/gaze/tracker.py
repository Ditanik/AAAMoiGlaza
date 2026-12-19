"""Захват лица и радужки с веб-камеры через MediaPipe Face Landmarker (ФТ-1).

Модель face_landmarker.task возвращает 478 точек лица, включая
10 точек радужки (468–472 — правый глаз человека, 473–477 — левый).

v3: дополнительно запрашиваем матрицу трансформации головы
(output_facial_transformation_matrixes) — из неё считаются yaw/pitch
и позиция головы для компенсации позы в калибровке.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
from mediapipe import Image as MpImage

# Путь к модели по умолчанию (рядом с корнем проекта)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"


def head_pose_from_matrix(m) -> tuple[float, float, tuple[float, float, float]]:
    """Euler-углы (yaw, pitch) и позиция головы из матрицы трансформации.

    m — матрица 4×4 (список списков или np.ndarray), переводящая каноническое
    метрическое лицо в пространство камеры MediaPipe (x вправо, y вниз,
    z вперёд, единицы ~ см). Возвращает (yaw, pitch, (tx, ty, tz)) в радианах
    и тех же единицах. Для регрессии важна монотонность, не конвенция.
    """
    R = np.asarray(m, dtype=float)[:3, :3]
    t = np.asarray(m, dtype=float)[:3, 3]
    # ZYX (yaw вокруг Y, pitch вокруг X, roll вокруг Z)
    sy = -R[2, 0]
    sy = float(np.clip(sy, -1.0, 1.0))
    yaw = float(np.arcsin(sy))
    pitch = float(np.arctan2(R[2, 1], R[2, 2]))
    return yaw, pitch, (float(t[0]), float(t[1]), float(t[2]))


class FaceTracker:
    """Обёртка над MediaPipe Face Landmarker.

    Использование:
        tracker = FaceTracker(running_mode="video")
        landmarks = tracker.process(frame_bgr, timestamp_ms)
        # landmarks: список NormalizedLandmark или None, если лицо не найдено
    """

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        running_mode: str = "video",  # "video" | "image"
        num_faces: int = 1,
        min_face_detection_confidence: float = 0.5,
        min_face_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Модель не найдена: {model_path}\n"
                "Скачайте face_landmarker.task:\n"
                "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                "face_landmarker/float16/1/face_landmarker.task"
            )

        mode = {
            "video": mp.tasks.vision.RunningMode.VIDEO,
            "image": mp.tasks.vision.RunningMode.IMAGE,
        }.get(running_mode)
        if mode is None:
            raise ValueError(f"Неизвестный режим: {running_mode} (ожидается 'video' или 'image')")

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=mode,
            num_faces=num_faces,
            min_face_detection_confidence=min_face_detection_confidence,
            min_face_presence_confidence=min_face_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = FaceLandmarker.create_from_options(options)
        self._running_mode = running_mode
        self._last_ts_ms = -1

    def process_full(self, frame_bgr: np.ndarray, timestamp_ms: int | None = None):
        """Возвращает (landmarks | None, pose | None).

        landmarks — 478 NormalizedLandmark; pose — (yaw, pitch, (tx, ty, tz)).
        """
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = MpImage(image_format=mp.ImageFormat.SRGB, data=rgb)

        if self._running_mode == "image":
            result = self._landmarker.detect(mp_image)
        else:
            if timestamp_ms is None:
                raise ValueError("Для video-режима нужен timestamp_ms")
            if timestamp_ms <= self._last_ts_ms:
                # Задержка на всякий случай: время должно строго возрастать
                timestamp_ms = self._last_ts_ms + 1
            self._last_ts_ms = timestamp_ms
            result = self._landmarker.detect_for_video(mp_image, int(timestamp_ms))

        if not result.face_landmarks:
            return None, None
        pose = None
        if result.facial_transformation_matrixes:
            pose = head_pose_from_matrix(result.facial_transformation_matrixes[0])
        return result.face_landmarks[0], pose

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int | None = None) -> Optional[list]:
        """Возвращает landmarks лица (478 NormalizedLandmark) или None.

        frame_bgr — кадр OpenCV (BGR). Для VIDEO-режима timestamp_ms должен
        монотонно возрастать (в миллисекундах). Для позы головы используйте
        process_full().
        """
        landmarks, _ = self.process_full(frame_bgr, timestamp_ms)
        return landmarks

    def release(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "FaceTracker":
        return self

    def __exit__(self, *exc) -> None:
        self.release()
